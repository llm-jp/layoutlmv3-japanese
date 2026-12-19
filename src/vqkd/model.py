# Portions adapted from microsoft/unilm beit2 (Copyright (c) Microsoft Corporation), MIT.
# See THIRD_PARTY_NOTICES.md.
"""VQ-KD tokenizer model (BEiT v2, Peng et al. 2022, Sec. 2.2 / App. D) matching the official layout.

Student normalization (explicit, independent of the teacher's): the student encoder sees ``2*x - 1`` for an
input ``x`` in [0, 1], i.e. mean 0.5 / std 0.5. This is the official ``process_type='default'`` (the public
BEiT v2 tokenizer was trained with it). Teachers normalize themselves (``teachers.py``).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from vqkd.quantizer import NormEMAVectorQuantizer
from vqkd.vit import ViT

STUDENT_MEAN = 0.5
STUDENT_STD = 0.5
GRID = 14  # 224 / 16


def reconstruction_loss(rec: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Official ``rec_loss_type='cosine'``: mean over images and patches of ``1 - cos(o_i, t_i)``.

    Both sides are l2-normalized explicitly (official calculate_rec_loss); targets are NOT otherwise
    standardized (no per-feature mean/std).
    """
    rec = F.normalize(rec.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    return (1.0 - (rec * target).sum(-1)).mean()


class VQKD(nn.Module):
    """Student only; the frozen teacher lives outside so DDP does not wrap it.

    Args:
        teacher_dim: feature size of the teacher (decoder output size).
        n_embed: codebook size K.
        code_dim: code dimension D.
        decoder_depth: transformer decoder layers (BEiT v2 default 3).
        kmeans_init: see :class:`NormEMAVectorQuantizer`.
    """

    def __init__(self, teacher_dim: int, n_embed: int = 8192, code_dim: int = 32, decay: float = 0.99,
                 beta: float = 1.0, decoder_depth: int = 3, kmeans_init: bool = True, dim: int = 768,
                 heads: int = 12, img_size: int = 224, patch_size: int = 16, dead_threshold: float = 0.0) -> None:
        super().__init__()
        self.n_embed = n_embed
        self.grid = img_size // patch_size
        self.encoder = ViT(img_size, patch_size, 3, dim, depth=12, num_heads=heads)
        self.encode_task_layer = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, code_dim))
        self.quantize = NormEMAVectorQuantizer(n_embed, code_dim, beta, decay, kmeans_init, dead_threshold)
        # decoder input: 1x1 "patch embed" 32 -> 768 on the 14x14 code map, then transformer blocks
        self.decoder = ViT(self.grid, 1, code_dim, dim, depth=decoder_depth, num_heads=heads)
        self.decode_task_layer = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, teacher_dim))
        for m in (self.encode_task_layer, self.decode_task_layer):
            m.apply(ViT._init_weights)

    def no_weight_decay_names(self) -> set[str]:
        return {"encoder.cls_token", "encoder.pos_embed", "decoder.cls_token", "decoder.pos_embed"}

    @staticmethod
    def preprocess(images01: torch.Tensor) -> torch.Tensor:
        """[0,1] -> student input ``(x - 0.5) / 0.5``."""
        return (images01 - STUDENT_MEAN) / STUDENT_STD

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalized image -> (straight-through z_q [B,N,D], commitment loss, indices [B,N])."""
        feats = self.encoder(x)
        with torch.autocast(device_type=x.device.type, enabled=False):  # official: task layer + VQ in fp32
            h = self.encode_task_layer(feats.float())
        return self.quantize(h)

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        b, n, d = z_q.shape
        code_map = z_q.transpose(1, 2).reshape(b, d, self.grid, self.grid)
        return self.decode_task_layer(self.decoder(code_map))

    def forward(self, images01: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Training/validation step.

        Args:
            images01: ``[B,3,224,224]`` float in [0,1].
            target: ``[B,196,teacher_dim]`` teacher features for the same images.

        Returns:
            ``(loss, parts)``; ``loss = rec + commit``; ``parts`` has detached ``rec``, ``commit``, ``indices``.
        """
        z_q, commit, idx = self.encode(self.preprocess(images01))
        rec = reconstruction_loss(self.decode(z_q), target)
        return rec + commit, {"rec": rec.detach(), "commit": commit.detach(), "indices": idx}

    @torch.no_grad()
    def get_codebook_indices(self, images01: torch.Tensor) -> torch.Tensor:
        """Codes for MIM targets / probing. Call in eval mode; wrap in bf16 autocast for speed.

        Args:
            images01: ``[B,3,224,224]`` float in [0,1] (squashed page).

        Returns:
            ``[B,196]`` int64 codes, row-major over the 14x14 grid.
        """
        if self.training:
            raise RuntimeError("call model.eval() before get_codebook_indices")
        return self.encode(self.preprocess(images01))[2].reshape(images01.shape[0], -1)
