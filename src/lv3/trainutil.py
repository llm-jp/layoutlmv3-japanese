"""Config, optimizer groups, schedule and atomic checkpointing for ``scripts/lv3/pretrain.py``."""
from __future__ import annotations

import json
import logging
import math
import os
import random
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import yaml

logger = logging.getLogger(__name__)
NO_DECAY_NAMES = ("cls_token", "pos_embed", "mask_token")


# ---------------------------------------------------------------------------------------------- config
def _set_dotted(cfg: dict, dotted: str, value) -> None:
    node = cfg
    *parents, leaf = dotted.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    """YAML file + ``section.key=value`` overrides (values parsed with ``yaml.safe_load``)."""
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        _set_dotted(cfg, key, yaml.safe_load(raw))
    return cfg


def to_namespace(obj):
    """Nested dict -> nested ``SimpleNamespace``."""
    return SimpleNamespace(**{k: to_namespace(v) for k, v in obj.items()}) if isinstance(obj, dict) else obj


def git_info(cwd: Path | None = None) -> dict:
    """Commit hash and dirty-file count (``unavailable`` outside a git repo)."""
    def run(*args):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty_files": len(run("status", "--porcelain").splitlines())}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unavailable", "dirty_files": -1}


# ---------------------------------------------------------------------------------------------- optimization
def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up to 1 over ``warmup`` steps, then linear decay to 0 at ``total``."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay for biases, norm weights (ndim < 2) and cls/pos/mask tokens."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        skip = p.ndim < 2 or name.endswith(".bias") or any(n in name for n in NO_DECAY_NAMES)
        (no_decay if skip else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def entropy_bits(hist: torch.Tensor) -> float:
    """Shannon entropy (bits) of a histogram of image-token codes."""
    p = hist.double() / hist.sum().clamp(min=1)
    p = p[p > 0]
    return float(-(p * torch.log2(p)).sum())


# ---------------------------------------------------------------------------------------------- checkpoints
def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def list_checkpoints(root: Path) -> list[Path]:
    return sorted((p for p in root.glob("step_*") if p.is_dir()), key=lambda p: int(p.name.split("_")[1]))


def is_valid_checkpoint(path: Path, world: int) -> bool:
    need = ["model.pt", "optim.pt", "meta.json", "config.json", "COMPLETE"] + [f"rng_rank{r:02d}.pt" for r in range(world)]
    return all((path / n).is_file() and (path / n).stat().st_size > 0 for n in need)


def find_latest_valid(root: Path, world: int) -> Path | None:
    for path in reversed(list_checkpoints(root)):
        if is_valid_checkpoint(path, world):
            return path
        logger.warning("skipping incomplete checkpoint %s", path)
    return None


def prune_checkpoints(root: Path, keep_last: int, keep_every: int) -> None:
    """Keep the newest ``keep_last`` and every checkpoint whose step is a multiple of ``keep_every``."""
    ckpts = list_checkpoints(root)
    for path in ckpts[:-keep_last] if keep_last else ckpts:
        if int(path.name.split("_")[1]) % keep_every:
            shutil.rmtree(path, ignore_errors=True)


def save_checkpoint(root: Path, step: int, model, optimizer, scheduler, meta: dict, rank: int,
                    keep_last: int = 3, keep_every: int = 50_000) -> Path:
    """Atomic: everything is written into ``.tmp_step_N`` and published with ``os.replace``.

    ``model`` is the unwrapped ``LayoutLMv3ForPretraining``. Every rank stores its own RNG state.
    """
    final, tmp = root / f"step_{step:07d}", root / f".tmp_step_{step:07d}"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    _barrier()
    torch.save(rng_state(), tmp / f"rng_rank{rank:02d}.pt")
    _barrier()
    if rank == 0:
        torch.save(model.state_dict(), tmp / "model.pt")
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, tmp / "optim.pt")
        model.config.save_pretrained(tmp)
        (tmp / "meta.json").write_text(json.dumps({"step": step, **meta}, indent=2))
        (tmp / "COMPLETE").write_text("ok\n")
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        prune_checkpoints(root, keep_last, keep_every)
        logger.info("saved checkpoint %s", final)
    _barrier()
    return final
