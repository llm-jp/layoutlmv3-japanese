# Portions adapted from huggingface/transformers models/layoutlmv3/modeling_layoutlmv3.py
# (Copyright 2022 Microsoft Research and The HuggingFace Inc. team), Apache-2.0. See THIRD_PARTY_NOTICES.md.
"""LayoutLMv3 pretraining model (MLM + MIM + WPA) with a fast forward path.

``self.layoutlmv3`` is a stock ``transformers.LayoutLMv3Model``; its ``state_dict`` keys are exactly HF's. The forward
pass does NOT call the HF encoder: it reuses HF's submodules for the embeddings and runs the encoder layers
through ``attention.encoder_layer_forward`` on the layers' own weights, with a differentiable relative bias.
"""
from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import LayoutLMv3Config, LayoutLMv3Model

from .attention import ATTN_ALIGN, BACKENDS, build_attention_bias, encoder_layer_forward, make_bucket_lut

NUM_PATCHES = 196
IGNORE = -100
SPAN_1D = 2048  # |position difference| supported by the 1D bucket LUT (sequence length <= 2048)
SPAN_2D = 1024  # coordinates are 0..1000 (< max_2d_position_embeddings=1024)


def build_config(vocab_size: int, **overrides) -> LayoutLMv3Config:
    """HF LayoutLMv3-base defaults + XLM-R values (max_position_embeddings 514, pad id 1, eps 1e-5)."""
    kwargs = dict(
        vocab_size=vocab_size, max_position_embeddings=514, input_size=224, patch_size=16, coordinate_size=128,
        shape_size=128, has_relative_attention_bias=True, has_spatial_attention_bias=True, rel_pos_bins=32,
        max_rel_pos=128, rel_2d_pos_bins=64, max_rel_2d_pos=256, visual_embed=True, text_embed=True,
        pad_token_id=1, layer_norm_eps=1e-5, type_vocab_size=1,  # as XLM-R and the official base config
    )
    kwargs.update(overrides)
    return LayoutLMv3Config(**kwargs)


def normalize_pixels(pixels_u8: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """uint8 [B,3,H,W] -> float, mean/std 0.5 (HF ``preprocessor_config.json``): (x/255 - 0.5)/0.5."""
    return (pixels_u8.to(dtype) * (2.0 / 255.0)) - 1.0


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    dev = x.device.type
    return torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype


def _float_dtype(device: torch.device) -> torch.dtype:
    """Autocast dtype if autocast is on for ``device``, else float32."""
    return torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else torch.float32


def _masked_ce(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, target: torch.Tensor):
    logits = F.linear(x, weight, bias).float()
    return F.cross_entropy(logits, target, reduction="sum"), (logits.argmax(-1) == target).sum()


class LayoutLMv3ForPretraining(nn.Module):
    """LayoutLMv3 with MLM / MIM / WPA heads and a fast attention backend.

    Args:
        config: ``LayoutLMv3Config`` (see ``build_config``).
        mim_vocab: number of image-token classes (8192).
        backend: ``"sdpa"`` (default), ``"flex"`` or ``"eager"`` (explicit softmax; the reference path).
        gradient_checkpointing: recompute each encoder layer in backward.
        mlm_chunk: rows per chunk of the (checkpointed) MLM logits/cross-entropy.
    """

    def __init__(self, config: LayoutLMv3Config, mim_vocab: int = 8192, backend: str = "sdpa",
                 gradient_checkpointing: bool = False, mlm_chunk: int = 4096) -> None:
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.config = config
        self.backend = backend
        self.gradient_checkpointing = gradient_checkpointing
        self.mlm_chunk = mlm_chunk
        self.layer_fn = encoder_layer_forward
        dim, vocab = config.hidden_size, config.vocab_size
        self.layoutlmv3 = LayoutLMv3Model(config)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        self.mlm_dense, self.mlm_norm = nn.Linear(dim, dim), nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.mlm_bias = nn.Parameter(torch.zeros(vocab))
        self.mim_dense, self.mim_norm = nn.Linear(dim, dim), nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.mim_out = nn.Linear(dim, mim_vocab)
        self.wpa_dense, self.wpa_out = nn.Linear(dim, dim), nn.Linear(dim, 1)
        self.register_buffer("lut_1d", make_bucket_lut(config.rel_pos_bins, config.max_rel_pos, SPAN_1D), persistent=False)
        self.register_buffer("lut_2d", make_bucket_lut(config.rel_2d_pos_bins, config.max_rel_2d_pos, SPAN_2D), persistent=False)
        self._init_new_parameters()

    # ------------------------------------------------------------------ init
    def _init_new_parameters(self) -> None:
        std = self.config.initializer_range
        bb = self.layoutlmv3
        with torch.no_grad():
            for lin in (self.mlm_dense, self.mim_dense, self.mim_out, self.wpa_dense, self.wpa_out):
                nn.init.normal_(lin.weight, std=std)
                nn.init.zeros_(lin.bias)
            nn.init.normal_(self.mask_token, std=std)
            nn.init.trunc_normal_(bb.cls_token, std=std, a=-2 * std, b=2 * std)  # HF init is zeros
            nn.init.trunc_normal_(bb.pos_embed, std=std, a=-2 * std, b=2 * std)

    def enable_compile(self, dynamic: bool = False) -> None:
        """Compile the per-layer function (one graph reused by the 12 layers; static shapes per padded length)."""
        import torch._dynamo as dynamo

        for name in ("cache_size_limit", "recompile_limit"):
            if hasattr(dynamo.config, name):
                setattr(dynamo.config, name, 64)
        self.layer_fn = torch.compile(encoder_layer_forward, dynamic=dynamic)

    # ------------------------------------------------------------------ embeddings
    def _embed_text(self, input_ids: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        """HF ``LayoutLMv3TextEmbeddings.forward`` (L160-199) with token_type_ids == 0."""
        e = self.layoutlmv3.embeddings
        pos_ids = e.create_position_ids_from_input_ids(input_ids, e.padding_idx)
        x = e.word_embeddings(input_ids) + e.token_type_embeddings.weight[0]
        x = x + e.position_embeddings(pos_ids) + e.calculate_spatial_position_embeddings(bbox)
        return e.dropout(e.LayerNorm(x))

    def _embed_visual(self, pixels: torch.Tensor, patch_mask: torch.Tensor | None) -> torch.Tensor:
        """HF ``forward_image`` (L603-618); MIM mask token replaces patch embeddings BEFORE cls / pos_embed."""
        bb = self.layoutlmv3
        x = bb.patch_embed.proj(pixels).flatten(2).transpose(1, 2)  # [B, 196, D]
        if patch_mask is not None:
            x = torch.where(patch_mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
        x = torch.cat([bb.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x], dim=1) + bb.pos_embed
        return bb.norm(x)

    def _layer_tensors(self, layer) -> tuple[torch.Tensor, ...]:
        a, o = layer.attention.self, layer.attention.output
        return (
            torch.cat([a.query.weight, a.key.weight, a.value.weight]), torch.cat([a.query.bias, a.key.bias, a.value.bias]),
            o.dense.weight, o.dense.bias, o.LayerNorm.weight, o.LayerNorm.bias,
            layer.intermediate.dense.weight, layer.intermediate.dense.bias,
            layer.output.dense.weight, layer.output.dense.bias, layer.output.LayerNorm.weight, layer.output.LayerNorm.bias,
        )

    # ------------------------------------------------------------------ encoder
    def encode(self, input_ids: torch.Tensor, bbox: torch.Tensor, attention_mask: torch.Tensor,
               pixels: torch.Tensor, patch_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Hidden states ``[B, T + 197, D]`` (text, then visual cls + 196 patches), as HF ``LayoutLMv3Model``.

        Args:
            input_ids: [B, T] long. bbox: [B, T, 4] long (0-1000). attention_mask: [B, T] (1 = real token).
            pixels: [B, 3, 224, 224] normalized floats. patch_mask: [B, 196] bool (True = replaced by mask token).
        """
        bb, cfg = self.layoutlmv3, self.config
        bsz, text_len = input_ids.shape
        dev = input_ids.device
        h = torch.cat([self._embed_text(input_ids, bbox), self._embed_visual(pixels, patch_mask)], dim=1)
        h = bb.dropout(bb.LayerNorm(h))
        n_real = h.shape[1]
        extra = (-n_real) % ATTN_ALIGN  # masked dummy tokens so the bias is kernel-aligned
        if extra:
            h = F.pad(h, (0, 0, 0, extra))
        n_vis = n_real - text_len
        positions = torch.cat([torch.arange(text_len, device=dev), torch.arange(n_vis, device=dev),
                               torch.zeros(extra, dtype=torch.long, device=dev)])
        full_bbox = torch.cat([bbox, bb.visual_bbox.to(dev).expand(bsz, -1, -1).long(),
                               torch.zeros(bsz, extra, 4, dtype=torch.long, device=dev)], dim=1)
        key_valid = torch.cat([attention_mask.bool(), torch.ones(bsz, n_vis, dtype=torch.bool, device=dev),
                               torch.zeros(bsz, extra, dtype=torch.bool, device=dev)], dim=1)
        enc = bb.encoder
        bias = build_attention_bias(
            enc.rel_pos_bias.weight, enc.rel_pos_x_bias.weight, enc.rel_pos_y_bias.weight, self.lut_1d, self.lut_2d,
            SPAN_1D, SPAN_2D, positions, full_bbox, key_valid, cfg.hidden_size // cfg.num_attention_heads,
            _compute_dtype(h),
        )
        fn = functools.partial(
            self.layer_fn, num_heads=cfg.num_attention_heads, eps=cfg.layer_norm_eps, hidden_p=cfg.hidden_dropout_prob,
            attn_p=cfg.attention_probs_dropout_prob, backend=self.backend, training=self.training,
        )
        for layer in enc.layer:
            tensors = self._layer_tensors(layer)
            if self.gradient_checkpointing and self.training:
                h = checkpoint(fn, h, bias, *tensors, use_reentrant=False)
            else:
                h = fn(h, bias, *tensors)
        return h[:, :n_real]

    # ------------------------------------------------------------------ heads / losses
    def _mlm_loss(self, hidden: torch.Tensor, target: torch.Tensor):
        x = self.mlm_norm(F.gelu(self.mlm_dense(hidden)))
        weight = self.layoutlmv3.embeddings.word_embeddings.weight  # tied decoder
        weight = weight.to(_compute_dtype(x)) if torch.is_autocast_enabled(x.device.type) else weight
        loss, correct = x.new_zeros((), dtype=torch.float32), x.new_zeros((), dtype=torch.long)
        for i in range(0, max(x.shape[0], 1), self.mlm_chunk):
            xs, ts = x[i:i + self.mlm_chunk], target[i:i + self.mlm_chunk]
            if self.training and torch.is_grad_enabled():
                l, c = checkpoint(_masked_ce, xs, weight, self.mlm_bias, ts, use_reentrant=False)
            else:
                l, c = _masked_ce(xs, weight, self.mlm_bias, ts)
            loss, correct = loss + l, correct + c
        return loss, correct

    def forward(self, input_ids, bbox, attention_mask, pixels, patch_mask, mlm_labels, image_codes, wpa_labels):
        """Pretraining losses. ``pixels`` are uint8 (normalized here, on the GPU).

        Returns a dict with ``loss`` (sum of the three per-token means), ``loss_sum`` (sum of the three NLL sums over
        all targets of the micro-batch, L = L_MLM + L_MIM + L_WPA), the individual
        losses, accuracies and counts.
        """
        bsz, text_len = input_ids.shape
        pix = normalize_pixels(pixels, _float_dtype(pixels.device))
        h = self.encode(input_ids, bbox, attention_mask, pix, patch_mask)
        h_text, h_patch = h[:, :text_len], h[:, text_len + 1:]

        sel = mlm_labels != IGNORE
        n_mlm = sel.sum()
        mlm_sum, mlm_ok = self._mlm_loss(h_text[sel], mlm_labels[sel].long())

        h_img = h_patch[patch_mask]
        x = self.mim_norm(F.gelu(self.mim_dense(h_img)))
        mim_logits = self.mim_out(x).float()
        tgt = image_codes[patch_mask].long()
        n_mim = tgt.numel()
        mim_sum = F.cross_entropy(mim_logits, tgt, reduction="sum")
        mim_ok = (mim_logits.argmax(-1) == tgt).sum()

        wsel = wpa_labels != IGNORE
        n_wpa = wsel.sum()
        wlogit = self.wpa_out(F.gelu(self.wpa_dense(h_text[wsel]))).squeeze(-1).float()
        wtgt = wpa_labels[wsel].float()
        wpa_sum = F.binary_cross_entropy_with_logits(wlogit, wtgt, reduction="sum")
        wpa_ok = ((wlogit > 0).float() == wtgt).sum()

        mlm_loss = mlm_sum / n_mlm.clamp(min=1)
        mim_loss = mim_sum / max(n_mim, 1)
        wpa_loss = wpa_sum / n_wpa.clamp(min=1)
        return {
            "loss": mlm_loss + mim_loss + wpa_loss, "loss_sum": mlm_sum + mim_sum + wpa_sum,
            "mlm_loss": mlm_loss.detach(), "mim_loss": mim_loss.detach(), "wpa_loss": wpa_loss.detach(),
            "mlm_correct": mlm_ok, "mim_correct": mim_ok, "wpa_correct": wpa_ok,
            "n_mlm": n_mlm, "n_mim": torch.tensor(n_mim, device=h.device), "n_wpa": n_wpa,
        }

    def backbone_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict of the HF backbone only, with HF's own key names (loadable into ``LayoutLMv3Model``)."""
        return self.layoutlmv3.state_dict()
