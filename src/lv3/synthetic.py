"""Synthetic pretraining batches of realistic shape (used by the export round-trip check)."""
from __future__ import annotations

import numpy as np
import torch

from .data import MaskCfg, build_sample, collate


def synthetic_sample(vocab: int, rng: np.random.Generator, n_tokens: int, cfg: MaskCfg | None = None) -> dict:
    """One page with ``n_tokens`` content pieces in lines of ~8 pieces, random image and codes."""
    cfg = cfg or MaskCfg(mask_id=vocab - 1, rand_high=vocab - 1)
    ids = rng.integers(4, vocab - 1, size=n_tokens).astype(np.int32)
    n_lines = -(-n_tokens // 8)
    x0, y0 = rng.integers(0, 800, n_lines), rng.integers(0, 950, n_lines)
    line_boxes = np.stack([x0, y0, x0 + rng.integers(20, 200, n_lines), y0 + rng.integers(10, 50, n_lines)], 1)
    boxes = np.clip(np.repeat(line_boxes, 8, axis=0)[:n_tokens], 0, 1000).astype(np.int16)
    image = rng.integers(0, 256, size=(3, 224, 224), dtype=np.uint8)
    codes = rng.integers(0, 8192, size=196)
    return build_sample(ids, boxes, image, codes, rng, cfg)


def synthetic_batch(batch_size: int, vocab: int, seed: int = 0, length_range: tuple[int, int] = (128, 510),
                    pad_multiple: int = 64) -> dict[str, torch.Tensor]:
    """Collated batch; content lengths uniform in ``length_range`` (CPU tensors)."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(length_range[0], length_range[1] + 1, size=batch_size)
    return collate([synthetic_sample(vocab, rng, int(n)) for n in lengths], pad_multiple)
