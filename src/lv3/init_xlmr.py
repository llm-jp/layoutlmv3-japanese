"""Initialize the LayoutLMv3 backbone from ``FacebookAI/xlm-roberta-base``."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

# 2D layout embeddings are not part of XLM-R (random init); everything else under embeddings/ and encoder.layer. is copied
_RANDOM_PREFIXES = (
    "embeddings.x_position_embeddings", "embeddings.y_position_embeddings",
    "embeddings.h_position_embeddings", "embeddings.w_position_embeddings",
)


def expected_copied_keys(target_keys: list[str]) -> set[str]:
    """Backbone keys that must come from XLM-R."""
    return {
        k for k in target_keys
        if (k.startswith("embeddings.") and not k.startswith(_RANDOM_PREFIXES)) or k.startswith("encoder.layer.")
    }


@torch.no_grad()
def init_from_xlmr(backbone: torch.nn.Module, orig_ids: np.ndarray, xlmr: str | Path = "FacebookAI/xlm-roberta-base") -> dict:
    """Copy XLM-R weights into a ``LayoutLMv3Model`` in place.

    XLM-R (``XLMRobertaModel``) and LayoutLMv3 share key names for ``embeddings.{word,position,token_type}_embeddings``,
    ``embeddings.LayerNorm`` and ``encoder.layer.N.*`` (verified in the two modeling files), so the mapping is by name.
    Word-embedding rows are gathered with ``orig_ids`` (DATA_FORMAT section 4). ``token_type_embeddings`` has one row
    in XLM-R and in our config (``type_vocab_size=1``).

    Returns:
        ``{"copied": [...], "random": [...]}`` key lists; asserts that nothing expected was skipped.
    """
    from transformers import AutoModel  # XLMRobertaModel

    model, info = AutoModel.from_pretrained(str(xlmr), add_pooling_layer=False, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:  # transformers only warns and initializes them randomly
        raise RuntimeError(f"XLM-R did not load cleanly: {info}")
    src = model.state_dict()
    src = {k.removeprefix("roberta."): v for k, v in src.items()}
    tgt = backbone.state_dict()
    orig_ids_t = torch.as_tensor(np.asarray(orig_ids), dtype=torch.long)
    if orig_ids_t.numel() != tgt["embeddings.word_embeddings.weight"].shape[0]:
        raise ValueError("orig_ids length != vocab size")
    copied: list[str] = []
    for key in sorted(expected_copied_keys(list(tgt))):
        if key not in src:
            raise KeyError(f"XLM-R has no tensor for {key}")
        value = src[key]
        if key == "embeddings.word_embeddings.weight":
            value = value[orig_ids_t]
        if tgt[key].shape != value.shape:
            raise ValueError(f"shape mismatch for {key}: {tuple(tgt[key].shape)} vs {tuple(value.shape)}")
        tgt[key].copy_(value)
        copied.append(key)
    assert set(copied) == expected_copied_keys(list(tgt)), "some expected tensors were not copied"
    random_keys = sorted(set(tgt) - set(copied))
    logger.info("copied %d tensors from XLM-R; randomly initialized: %s", len(copied), random_keys)
    return {"copied": copied, "random": random_keys}
