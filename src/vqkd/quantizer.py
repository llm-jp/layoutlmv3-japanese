# Portions adapted from microsoft/unilm beit2 (Copyright (c) Microsoft Corporation), MIT.
# See THIRD_PARTY_NOTICES.md.
"""NormEMAVectorQuantizer, following the official BEiT v2 ``norm_ema_quantizer.py`` (MIT).

Official behavior kept: l2-normalized inputs and codebook, nearest code by cosine, codebook updated only by
EMA (no gradients), unused codes keep their weights, commitment loss ``beta * mse(sg[z_q], z)``,
straight-through estimator, cosine k-means (10 iters) on the first batch.

Deviations: (1) k-means runs on rank 0 over the batches GATHERED from all ranks and the result is broadcast
(upstream: every rank clusters its own batch, the ranks diverge); (2) no EMA update in eval mode (upstream updates
``cluster_size`` in eval, which makes held-out statistics depend on eval order); (3) re-initialization of rarely used
codes if ``dead_threshold > 0`` (``c_k <- 0.99 c_k + 0.01 n_k``; a code with ``c_k < 0.1`` is replaced by
a random encoder output of the current batch and ``c_k`` is set to 0.1; off by default, as upstream). State-dict keys equal the official ones (``embedding.weight``, ``embedding.initted``,
``cluster_size``) so public checkpoints load; the codebook lives in buffers, not Parameters.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

KMEANS_ITERS = 10
_CHUNK = 16384  # rows per similarity block in k-means (bounds the N x K matrix)


def _dist_on() -> bool:
    return dist.is_available() and dist.is_initialized()


def kmeans_cosine(samples: torch.Tensor, k: int, iters: int = KMEANS_ITERS,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Spherical k-means on unit vectors. Empty clusters keep their previous mean (as upstream).

    Args:
        samples: ``[N, D]`` l2-normalized vectors.
        k: number of clusters.
        iters: Lloyd iterations.
        generator: RNG for the initial sample (on ``samples.device``).

    Returns:
        ``[k, D]`` unit-norm centroids.
    """
    n = samples.shape[0]
    if n >= k:
        idx = torch.randperm(n, device=samples.device, generator=generator)[:k]
    else:
        idx = torch.randint(0, n, (k,), device=samples.device, generator=generator)
    means = samples[idx].clone()
    for _ in range(iters):
        buckets = torch.cat([(samples[i:i + _CHUNK] @ means.t()).argmax(1) for i in range(0, n, _CHUNK)])
        bins = torch.bincount(buckets, minlength=k)
        sums = torch.zeros_like(means).index_add_(0, buckets, samples)
        new = F.normalize(sums / bins.clamp(min=1)[:, None], dim=-1)
        means = torch.where((bins == 0)[:, None], means, new)
    return means


class _Codebook(nn.Module):
    """Holder so that the buffers are named ``embedding.weight`` / ``embedding.initted`` like upstream."""

    def __init__(self, k: int, d: int, kmeans_init: bool) -> None:
        super().__init__()
        w = torch.zeros(k, d) if kmeans_init else F.normalize(torch.randn(k, d), dim=-1)
        self.register_buffer("weight", w)
        self.register_buffer("initted", torch.tensor([0.0 if kmeans_init else 1.0]))


class NormEMAVectorQuantizer(nn.Module):
    """Vector quantizer with l2-normalized lookup and EMA codebook.

    Args:
        n_embed: codebook size K.
        embedding_dim: code dimension D.
        beta: commitment weight.
        decay: EMA decay.
        kmeans_init: initialize the codebook with k-means on the first training batch.
    """

    def __init__(self, n_embed: int = 8192, embedding_dim: int = 32, beta: float = 1.0, decay: float = 0.99,
                 kmeans_init: bool = True, dead_threshold: float = 0.0) -> None:
        super().__init__()
        self.n_embed, self.dim, self.beta, self.decay = n_embed, embedding_dim, beta, decay
        # > 0: codes whose EMA count drops below this are moved onto current inputs (off = upstream)
        self.dead_threshold = dead_threshold
        self.embedding = _Codebook(n_embed, embedding_dim, kmeans_init)
        self.register_buffer("cluster_size", torch.zeros(n_embed))  # EMA code counts: statistic only
        self._ready = False  # cached "codebook initialized" flag: avoids a GPU sync on every step

    @torch.no_grad()
    def _init_codebook(self, z: torch.Tensor) -> None:
        """K-means on the first batch of ALL ranks, computed once on rank 0 and broadcast."""
        if _dist_on():
            parts = [torch.empty_like(z) for _ in range(dist.get_world_size())]
            dist.all_gather(parts, z.contiguous())  # equal batch sizes per rank (drop_last)
            data = torch.cat(parts)
        else:
            data = z
        if not _dist_on() or dist.get_rank() == 0:
            self.embedding.weight.copy_(kmeans_cosine(data, self.n_embed))
        if _dist_on():
            dist.broadcast(self.embedding.weight, src=0)
        self.embedding.initted.fill_(1.0)

    @torch.no_grad()
    def _ema_update(self, z: torch.Tensor, idx: torch.Tensor) -> None:
        bins = torch.bincount(idx, minlength=self.n_embed).to(z.dtype)
        sums = torch.zeros(self.n_embed, self.dim, device=z.device, dtype=z.dtype).index_add_(0, idx, z)
        if _dist_on():
            dist.all_reduce(bins)
            dist.all_reduce(sums)
        self.cluster_size.mul_(self.decay).add_(bins, alpha=1 - self.decay)
        mean_dir = F.normalize(sums / bins.clamp(min=1)[:, None], dim=-1)
        mean_dir = torch.where((bins == 0)[:, None], self.embedding.weight, mean_dir)  # unused codes keep weight
        self.embedding.weight.mul_(self.decay).add_(mean_dir, alpha=1 - self.decay)
        self.embedding.weight.copy_(F.normalize(self.embedding.weight, dim=-1))
        if self.dead_threshold > 0:
            self._restart_dead(z)

    @torch.no_grad()
    def _restart_dead(self, z: torch.Tensor) -> None:
        """Move codes with EMA count < ``dead_threshold`` onto random inputs of rank 0's batch (broadcast)."""
        dead = self.cluster_size < self.dead_threshold  # identical on all ranks (all-reduced counts)
        n = int(dead.sum())
        if n == 0:
            return
        new = z[torch.randint(0, z.shape[0], (n,), device=z.device)]
        if _dist_on():
            dist.broadcast(new, src=0)
        self.embedding.weight[dead] = new
        self.cluster_size[dead] = self.dead_threshold  # grace period: not restarted again on the next step

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize.

        Args:
            z: ``[B, N, D]`` encoder outputs (any float dtype; computed in float32).

        Returns:
            ``(z_q, commit_loss, indices)``: straight-through quantized ``[B, N, D]`` (unit norm), scalar loss,
            ``[B, N]`` code indices.
        """
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = F.normalize(z.float(), dim=-1)
            flat = z.reshape(-1, self.dim)
            if not self._ready:
                if self.embedding.initted.item() == 0.0:
                    if not self.training:
                        raise RuntimeError("codebook not initialized (k-means runs on the first training batch)")
                    self._init_codebook(flat.detach())
                self._ready = True
            # argmax cosine == argmin of the l2 distance between unit vectors (BEiT v2 Eq. 1)
            idx = (flat @ self.embedding.weight.t()).argmax(1)
            z_q = self.embedding.weight[idx].view_as(z)
            if self.training:
                self._ema_update(flat.detach(), idx)
            loss = self.beta * F.mse_loss(z_q.detach(), z)
            z_q = z + (z_q - z).detach()  # straight-through
        return z_q, loss, idx.view(z.shape[:-1])

    @torch.no_grad()
    def max_rank_divergence(self) -> float:
        """Largest |codebook - rank-0 codebook| over ranks (0.0 expected); cheap desync detector."""
        if not _dist_on():
            return 0.0
        ref = self.embedding.weight.clone()
        dist.broadcast(ref, src=0)
        d = (self.embedding.weight - ref).abs().max()
        dist.all_reduce(d, op=dist.ReduceOp.MAX)
        return float(d)
