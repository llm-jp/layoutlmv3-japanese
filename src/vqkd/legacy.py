"""Load a VQ-KD checkpoint into :class:`vqkd.model.VQKD`: ours (``train_vqkd.py``) or the public BEiT v2 one.

The public BEiT v2 tokenizer ``vqkd_encoder_base_decoder_3x768x12_clip`` (microsoft/unilm beit2 README; release
asset https://github.com/addf400/files/releases/tag/BEiT-v2, downloaded by ``scripts/download_assets.sh``) uses the
official ``modeling_vqkd.py`` layout, which :mod:`vqkd.vit` reproduces name-for-name, so a strict load works after
removing exactly the named non-student entries below.
"""
from __future__ import annotations

from pathlib import Path

import torch

from vqkd.model import VQKD

# Entries of the official state dict that are not part of the student tokenizer.
_DROP_PREFIXES = ("loss.", "teacher_model.", "scaling_layer.")
# Upstream-only quantizer state: embedding.cluster_size / embed_avg are never read by the update rule
# (the codebook is EMA'd directly).
_DROP_KEYS = ("quantize.embedding.cluster_size", "quantize.embedding.embed_avg")


def load_vqkd_checkpoint(path: str | Path, device: str = "cpu") -> VQKD:
    """Load a VQ-KD checkpoint (official or written by train_vqkd.py) strictly into our model (eval mode).

    Raises:
        RuntimeError: if any key is missing/unexpected after removing the documented non-student entries.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    sd = {k: v for k, v in sd.items() if not k.startswith(_DROP_PREFIXES) and k not in _DROP_KEYS}
    teacher_dim = sd["decode_task_layer.2.weight"].shape[0]  # 512 for the public (CLIP) one, 1024 for DiT-large
    n_embed, code_dim = sd["quantize.embedding.weight"].shape
    model = VQKD(teacher_dim, n_embed=n_embed, code_dim=code_dim, decoder_depth=_count_blocks(sd, "decoder"))
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def _count_blocks(sd: dict[str, torch.Tensor], prefix: str) -> int:
    return 1 + max(int(k.split(".")[2]) for k in sd if k.startswith(f"{prefix}.blocks."))
