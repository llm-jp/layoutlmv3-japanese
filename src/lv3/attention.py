# Portions adapted from huggingface/transformers models/layoutlmv3/modeling_layoutlmv3.py
# (Copyright 2022 Microsoft Research and The HuggingFace Inc. team), Apache-2.0. See THIRD_PARTY_NOTICES.md.
"""Fast attention path for the LayoutLMv3 encoder.

The functions here reproduce, with gradients and with fast kernels, what
``transformers.models.layoutlmv3.modeling_layoutlmv3`` does:

* relative-position bucketing (``LayoutLMv3Encoder.relative_position_bucket``, L392-413),
* 1D / 2D relative bias (``_cal_1d_pos_emb`` L415-430, ``_cal_2d_pos_emb`` L432-457) -- HF wraps the
  table lookup in ``torch.no_grad`` so the tables never train; here the lookup is differentiable,
* self-attention scores ``q k^T / sqrt(d) + (rel_pos + rel_2d_pos) / sqrt(d) + mask`` (L263-272),
* post-LN encoder layer (SelfOutput L292-303, Intermediate L485-497, Output L501-512).

HF's CogView ``alpha = 32`` softmax (L223-233) is mathematically a plain softmax, which is used here.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MASK_VALUE = -1.0e9
ATTN_ALIGN = 16  # efficient-attention backward allocates grad_bias with a last dim padded to 16
BACKENDS = ("sdpa", "flex", "eager")


def relative_position_bucket(relative_position: torch.Tensor, num_buckets: int, max_distance: int) -> torch.Tensor:
    """Bidirectional T5 bucketing, a line-by-line port of HF ``relative_position_bucket``."""
    num_buckets //= 2
    ret = (relative_position > 0).long() * num_buckets
    n = torch.abs(relative_position)
    max_exact = num_buckets // 2
    is_small = n < max_exact
    val_if_large = max_exact + (
        torch.log(n.float() / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact)
    ).to(torch.long)
    val_if_large = torch.min(val_if_large, torch.full_like(val_if_large, num_buckets - 1))
    return ret + torch.where(is_small, n, val_if_large)


def make_bucket_lut(num_buckets: int, max_distance: int, span: int) -> torch.Tensor:
    """Look-up table ``lut[d + span] = bucket(d)`` for integer differences ``d in [-span, span]``."""
    diffs = torch.arange(-span, span + 1, dtype=torch.long)
    return relative_position_bucket(diffs, num_buckets, max_distance).to(torch.int32)


def build_attention_bias(
    w_1d: torch.Tensor,
    w_x: torch.Tensor,
    w_y: torch.Tensor,
    lut_1d: torch.Tensor,
    lut_2d: torch.Tensor,
    span_1d: int,
    span_2d: int,
    positions: torch.Tensor,
    bbox: torch.Tensor,
    key_valid: torch.Tensor,
    head_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dense additive attention bias ``[B, H, L, L]`` with gradients to the three bias tables.

    ``bias = (rel_pos[p_j - p_i] + rel_x[x0_j - x0_i] + rel_y[y1_j - y1_i]) / sqrt(d)``; padded keys get
    ``MASK_VALUE``. The three tables are combined into one ``[bins1d*binsx*binsy + 1, H]`` table (the last row
    is the mask value) so that the whole bias is a single ``F.embedding`` (sort-based, deterministic backward).

    Args:
        w_1d, w_x, w_y: ``nn.Linear(bins, heads, bias=False).weight`` of shape ``[H, bins]`` (fp32 master).
        lut_1d, lut_2d: bucket look-up tables (``make_bucket_lut``).
        span_1d, span_2d: offsets of the look-up tables.
        positions: ``[L]`` long, 1D position ids (HF: text ``arange(T)`` then visual ``arange(197)``).
        bbox: ``[B, L, 4]`` long, final boxes (text boxes, then visual boxes).
        key_valid: ``[B, L]`` bool, False for padded keys.
        head_dim: attention head size (scale ``1/sqrt(d)`` is folded into the tables).
        dtype: compute dtype of the returned bias.
    """
    n1, nx, ny = w_1d.shape[1], w_x.shape[1], w_y.shape[1]
    scale = 1.0 / math.sqrt(head_dim)
    table = (
        w_1d.t()[:, None, None, :] + w_x.t()[None, :, None, :] + w_y.t()[None, None, :, :]
    ).reshape(n1 * nx * ny, -1) * scale
    mask_row = table.new_full((1, table.shape[1]), MASK_VALUE)
    table = torch.cat([table, mask_row.detach()], dim=0).to(dtype)
    mask_idx = n1 * nx * ny

    i1 = lut_1d[(positions[None, :] - positions[:, None]) + span_1d]  # [L, L] int32
    x, y = bbox[..., 0], bbox[..., 3]
    ix = lut_2d[(x.unsqueeze(-2) - x.unsqueeze(-1)) + span_2d]  # [B, L, L] int32
    iy = lut_2d[(y.unsqueeze(-2) - y.unsqueeze(-1)) + span_2d]
    idx = (i1[None] * nx + ix) * ny + iy
    idx = torch.where(key_valid[:, None, :], idx, mask_idx).int()
    return F.embedding(idx, table).permute(0, 3, 1, 2).contiguous()


def _sdpa(q, k, v, bias, dropout_p):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    # CUDA: the memory-efficient kernel is the one whose backward returns grad_bias
    # (torch/_meta_registrations.py: _efficient_attention_backward, grad_input_mask[3]); CPU: math (flash-CPU has no bias grad)
    backend = SDPBackend.EFFICIENT_ATTENTION if q.is_cuda else SDPBackend.MATH
    with sdpa_kernel([backend]):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dropout_p)


def _eager(q, k, v, bias, dropout_p):
    scores = torch.matmul(q / math.sqrt(q.shape[-1]), k.transpose(-1, -2)) + bias
    probs = F.dropout(torch.softmax(scores, dim=-1), dropout_p, dropout_p > 0)
    return torch.matmul(probs, v)


def _flex(q, k, v, bias, dropout_p):
    from torch.nn.attention.flex_attention import flex_attention

    if dropout_p > 0:
        raise ValueError("flex backend has no attention dropout; set attention_probs_dropout_prob=0")

    def score_mod(score, b, h, qi, kv):
        return score + bias[b, h, qi, kv]

    return flex_attention(q, k, v, score_mod=score_mod)


def encoder_layer_forward(
    h, bias, qkv_w, qkv_b, o_w, o_b, ln1_w, ln1_b, f1_w, f1_b, f2_w, f2_b, ln2_w, ln2_b,
    *, num_heads: int, eps: float, hidden_p: float, attn_p: float, backend: str, training: bool,
):
    """One post-LN LayoutLMv3 layer on explicit weights (so one compiled graph serves all 12 layers)."""
    bsz, length, dim = h.shape
    qkv = F.linear(h, qkv_w, qkv_b).view(bsz, length, 3, num_heads, dim // num_heads)
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))  # [B, H, L, dh]
    attn = {"sdpa": _sdpa, "eager": _eager, "flex": _flex}[backend]
    ctx = attn(q, k, v, bias, attn_p if training else 0.0)
    ctx = ctx.transpose(1, 2).reshape(bsz, length, dim)
    out = F.dropout(F.linear(ctx, o_w, o_b), hidden_p, training)
    h = F.layer_norm(out + h, (dim,), ln1_w, ln1_b, eps)
    ffn = F.gelu(F.linear(h, f1_w, f1_b))
    ffn = F.dropout(F.linear(ffn, f2_w, f2_b), hidden_p, training)
    return F.layer_norm(ffn + h, (dim,), ln2_w, ln2_b, eps)
