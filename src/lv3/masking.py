# Portions adapted from microsoft/unilm beit/masking_generator.py (Copyright (c) Microsoft Corporation), MIT.
# See THIRD_PARTY_NOTICES.md.
"""Vectorized masking for LayoutLMv3 pretraining (numpy only, no per-token Python loops).

* MLM: 30 % span masking, Poisson(3) span lengths (min 1), BERT 80/10/10 replacement.
* MIM: BEiT blockwise masking of the 14x14 patch grid (port of BEiT's ``MaskingGenerator``).
* WPA: aligned / unaligned labels for unmasked, non-special text tokens.
"""
from __future__ import annotations

import math

import numpy as np

IGNORE = -100
GRID = 14


def span_mask(n: int, rng: np.random.Generator, ratio: float = 0.30, lam: float = 3.0) -> np.ndarray:
    """Boolean mask over ``n`` candidate tokens with exactly ``round(ratio*n)`` (>=1) masked tokens in Poisson spans.

    Span lengths ~ max(1, Poisson(lam)), the last one trimmed to hit the target. The spans are placed without
    overlap by drawing, for each span, the number of unmasked tokens before it (sorted uniform draws = a uniform
    composition of the ``n - k`` unmasked tokens into ``m + 1`` gaps). Cost is O(#spans).
    """
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    k = min(n, max(1, int(round(n * ratio))))
    lens = np.maximum(rng.poisson(lam, int(k / max(lam, 1.0) * 1.5) + 4), 1)
    while lens.sum() < k:
        lens = np.concatenate([lens, np.maximum(rng.poisson(lam, 8), 1)])
    cum = np.cumsum(lens)
    m = int(np.searchsorted(cum, k)) + 1
    lens = lens[:m].copy()
    lens[-1] -= cum[m - 1] - k
    cuts = np.sort(rng.integers(0, n - k + 1, size=m))
    starts = cuts + (np.cumsum(lens) - lens)
    delta = np.zeros(n + 1, dtype=np.int32)
    delta[starts] += 1
    delta[starts + lens] -= 1
    return np.cumsum(delta[:n]) > 0


def mask_text(
    ids: np.ndarray, special: np.ndarray, rng: np.random.Generator, mask_id: int, rand_low: int, rand_high: int,
    ratio: float = 0.30, lam: float = 3.0, p_mask: float = 0.8, p_random: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Span-mask the non-special tokens of one sequence.

    Args:
        ids: [n] token ids. special: [n] bool, True for <s>, </s>, <pad> (never masked).
        rand_low, rand_high: random replacement ids are drawn from ``[rand_low, rand_high)`` (non-special vocab).

    Returns:
        (masked ids, labels with -100 at unmasked positions, bool mask of selected positions).
    """
    cand = np.flatnonzero(~special)
    pos = cand[span_mask(len(cand), rng, ratio, lam)]
    out = ids.copy()
    labels = np.full(ids.shape, IGNORE, dtype=np.int32)
    labels[pos] = ids[pos]
    r = rng.random(len(pos))
    out[pos[r < p_mask]] = mask_id
    rnd = (r >= p_mask) & (r < p_mask + p_random)
    out[pos[rnd]] = rng.integers(rand_low, rand_high, size=int(rnd.sum()))
    selected = np.zeros(ids.shape, dtype=bool)
    selected[pos] = True
    return out, labels, selected


class BlockMaskGenerator:
    """BEiT ``MaskingGenerator`` (beit/masking_generator.py) with a numpy RNG and slice assignment.

    Blocks of area ~U[min_num_patches, remaining] and aspect ratio log-uniform in [min_aspect, 1/min_aspect] are
    dropped at random positions (up to 10 attempts per block) until ``num_masking_patches`` are masked or a
    block cannot be placed.
    """

    def __init__(self, grid: int = GRID, mask_ratio: float = 0.40, min_num_patches: int = 16,
                 max_num_patches: int | None = None, min_aspect: float = 0.3) -> None:
        self.height = self.width = grid
        self.num_masking_patches = int(grid * grid * mask_ratio)
        self.min_num_patches = min_num_patches
        self.max_num_patches = self.num_masking_patches if max_num_patches is None else max_num_patches
        self.log_aspect = (math.log(min_aspect), math.log(1.0 / min_aspect))

    def _place(self, mask: np.ndarray, rng: np.random.Generator, max_mask_patches: int) -> int:
        for _ in range(10):
            # Python random.uniform semantics (BEiT): a + (b-a)*U also when b < a near the end of masking;
            # numpy's Generator.uniform raises in that case.
            target_area = self.min_num_patches + (max_mask_patches - self.min_num_patches) * rng.random()
            aspect = math.exp(rng.uniform(*self.log_aspect))
            h = int(round(math.sqrt(target_area * aspect)))
            w = int(round(math.sqrt(target_area / aspect)))
            if w < self.width and h < self.height:
                top = int(rng.integers(0, self.height - h + 1))
                left = int(rng.integers(0, self.width - w + 1))
                new = h * w - int(mask[top:top + h, left:left + w].sum())
                if 0 < new <= max_mask_patches:
                    mask[top:top + h, left:left + w] = True
                    return new
        return 0

    def __call__(self, rng: np.random.Generator) -> np.ndarray:
        """Return a flat boolean mask [grid*grid], True = masked."""
        mask = np.zeros((self.height, self.width), dtype=bool)
        count = 0
        while count < self.num_masking_patches:
            delta = self._place(mask, rng, min(self.num_masking_patches - count, self.max_num_patches))
            if delta == 0:
                break
            count += delta
        return mask.reshape(-1)


def wpa_labels(boxes: np.ndarray, eligible: np.ndarray, patch_mask: np.ndarray, grid: int = GRID) -> np.ndarray:
    """WPA targets: 1 (aligned) if the patch containing the center of the token's box is unmasked, else 0.

    Args:
        boxes: [n, 4] 0-1000 boxes (x0, y0, x1, y1). eligible: [n] bool, unmasked non-special non-pad tokens.
        patch_mask: [grid*grid] bool, True = masked patch.

    Returns:
        int8 [n] with -100 for ineligible tokens.
    """
    b = boxes.astype(np.int32)
    col = np.clip((b[:, 0] + b[:, 2]) * grid // 2000, 0, grid - 1)  # floor(14c/1000), c = exact center; c=1000 -> 13
    row = np.clip((b[:, 1] + b[:, 3]) * grid // 2000, 0, grid - 1)  # floor(14c/1000), c = exact center; c=1000 -> 13
    aligned = ~patch_mask[row * grid + col]
    return np.where(eligible, aligned.astype(np.int8), np.int8(IGNORE))
