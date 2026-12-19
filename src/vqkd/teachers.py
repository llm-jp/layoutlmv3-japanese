"""Frozen DiT-large teacher: ``[B,3,224,224]`` in [0,1] -> ``[B,196,1024]`` patch features (14x14 grid).

The wrapper normalizes with the mean/std of the HF image-processor config (read at construction, stored as buffers).
The HF load goes through :func:`_load`, which asserts that no checkpoint key is missing or unexpected.

DiT (``BeitModel``): if ``config.use_mean_pooling`` the in-model ``layernorm`` is ``Identity`` and the final norm lives
in the pooler. The pre-trained DiT final norm is the ``layernorm`` of ``BeitForMaskedImageModeling`` (applied before
``lm_head``); we load that class and apply exactly that norm, also to intermediate layers (transformers 5.16.1).
"""
from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)

TEACHERS = {"dit": "microsoft/dit-large"}
GRID = 14


def processor_stats(hub_id: str) -> tuple[list[float], list[float]]:
    """Mean/std from the HF image-processor config of ``hub_id`` (no image processing is done)."""
    from transformers import AutoImageProcessor

    proc = AutoImageProcessor.from_pretrained(hub_id)
    return list(proc.image_mean), list(proc.image_std)


def _load(cls, hub_id: str, allow_unexpected: tuple[str, ...] = (), **kwargs):
    """``from_pretrained`` + assertion that nothing is missing/mismatched/unexpected (bar the allow-list)."""
    model, info = cls.from_pretrained(hub_id, output_loading_info=True, **kwargs)
    unexpected = sorted(k for k in info["unexpected_keys"] if not k.startswith(allow_unexpected))
    problems = {"missing": sorted(info["missing_keys"]), "unexpected": unexpected,
                "mismatched": sorted(info["mismatched_keys"])}
    if any(problems.values()):
        raise RuntimeError(f"{hub_id}: checkpoint does not load cleanly: {problems}")
    return model


class Teacher(nn.Module):
    """Base class: normalization + frozen eval-mode bookkeeping. Subclasses implement ``features``."""

    out_dim: int

    def __init__(self, hub_id: str) -> None:
        super().__init__()
        mean, std = processor_stats(hub_id)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def _freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "Teacher":  # teachers never leave eval mode
        return super().train(False)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, images01: torch.Tensor) -> torch.Tensor:
        """``[B,3,224,224]`` in [0,1] -> ``[B,196,out_dim]``."""
        out = self.features((images01 - self.mean) / self.std)
        if out.shape[1] != GRID * GRID:
            raise RuntimeError(f"teacher returned {out.shape[1]} tokens, expected {GRID * GRID}")
        return out


class DiTTeacher(Teacher):
    """DiT-large (BEiT architecture, LayerScale + split q/v bias), optional intermediate layer.

    Args:
        layer: ``None`` = final layer. ``k`` = ``hidden_states[k]`` of ``BeitModel`` (0 = embeddings,
            ``num_hidden_layers`` = last block output, pre-norm), passed through the same final norm.
    """

    def __init__(self, hub_id: str = TEACHERS["dit"], layer: int | None = None) -> None:
        super().__init__(hub_id)
        from transformers import BeitForMaskedImageModeling

        m = _load(BeitForMaskedImageModeling, hub_id)
        self.beit, self.final_norm = m.beit, m.layernorm
        self.layer = layer
        self.out_dim = m.config.hidden_size  # 1024
        logger.info("DiT %s: use_mean_pooling=%s", hub_id, m.config.use_mean_pooling)
        self._freeze()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        hidden_states = self.beit(pixel_values=x, output_hidden_states=True).hidden_states
        # tuple of depth+1 pre-norm tensors (embeddings, block 1..depth; tie_last_hidden_states=False)
        h = hidden_states[-1 if self.layer is None else self.layer]
        # mirror BeitForMaskedImageModeling.forward: layernorm(beit.layernorm(h)); beit.layernorm is Identity
        # when config.use_mean_pooling, otherwise a loaded LayerNorm (the load check guarantees it is loaded)
        return self.final_norm(self.beit.layernorm(h))[:, 1:]


def build_teacher(name: str, layer: int | None = None) -> Teacher:
    """Build the frozen teacher by short name (``dit``); ``layer`` = hidden_states index (``None`` = last)."""
    if name not in TEACHERS:
        raise ValueError(f"unknown teacher {name!r}; choose from {sorted(TEACHERS)}")
    return DiTTeacher(layer=layer)
