"""Precompute VQ-KD codes for the 224x224 corpus shards (DATA_FORMAT 1 -> 2). Multi-GPU, atomic, resumable.

    torchrun --standalone --nproc_per_node=8 scripts/vqkd/encode_corpus.py \
        --ckpt runs/vqkd_dit_l16/model-epoch100.pt --tokenizer-name vqkd_dit_l16

Outputs per complete shard (``.done`` present): ``{out}/{split}-{n:06d}.keys.txt`` then ``....npy``
(uint16 [n, 196]); the npy is written last and atomically, so its existence means the shard is finished and
re-runs skip it. Pending shards are split over ranks by index; each rank streams all of its shards through one
DataLoader (decode in workers) and writes a shard as soon as its last row arrives.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch
from _common import ROOT, barrier, setup_dist
from torch.utils.data import DataLoader

from vqkd.data import CorpusPages, index_tar, to_unit_float
from vqkd.legacy import load_vqkd_checkpoint


def write_atomic(path: Path, writer) -> None:
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def save_npy(path: Path, arr: np.ndarray) -> None:
    with open(path, "wb") as f:  # file object: np.save must not append ".npy" to the .tmp name
        np.save(f, arr)


def pending_shards(corpus: Path, out: Path, splits: list[str]) -> list[Path]:
    """Complete (``.done``) tar shards whose code file does not exist yet, in a stable order."""
    todo = []
    for split in splits:
        for tar in sorted(corpus.glob(f"{split}-*.tar")):
            if tar.with_suffix(".done").exists() and not (out / f"{tar.stem}.npy").exists():
                todo.append(tar)
    return todo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer-name", required=True)
    p.add_argument("--corpus-root", default=str(ROOT / "data/corpus/shards"))
    p.add_argument("--out-root", default=str(ROOT / "data/corpus/codes"))
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--max-shards", type=int, default=None, help="smoke test: only the first N pending shards")
    a = p.parse_args()

    rank, world, local, device = setup_dist()
    out = Path(a.out_root) / a.tokenizer_name
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "meta.json"
    if meta.exists() and json.loads(meta.read_text())["ckpt"] != str(Path(a.ckpt).resolve()):
        raise SystemExit(f"{out} holds codes from {json.loads(meta.read_text())['ckpt']}; use another --tokenizer-name")
    todo = pending_shards(Path(a.corpus_root), out, a.splits)
    if a.max_shards:
        todo = todo[: a.max_shards]
    mine = todo[rank::world]
    if rank == 0:
        write_atomic(meta, lambda t: t.write_text(json.dumps(
            {"ckpt": str(Path(a.ckpt).resolve()), "ckpt_mtime": Path(a.ckpt).stat().st_mtime,
             "input": "224x224 jpg -> float [0,1]; student norm (x-0.5)/0.5 inside model",
             "precision": "bf16 autocast encoder, fp32 task layer + nearest-code"}, indent=1)))
    print(f"[rank {rank}] {len(mine)} of {len(todo)} pending shards", flush=True)
    if not mine:
        barrier()
        return

    model = load_vqkd_checkpoint(a.ckpt, device)
    assert model.n_embed <= 65536
    indexes = [index_tar(t) for t in mine]
    ds = CorpusPages(mine, indexes)
    loader = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=True, shuffle=False,
                        prefetch_factor=4)  # shuffle=False keeps rows in order
    buffers = [np.empty((len(ix), 196), dtype=np.uint16) for ix in indexes]
    remaining = [len(ix) for ix in indexes]
    t0, done_pages, n_batches = time.time(), 0, 0
    with torch.no_grad():
        for imgs, slots, rows in loader:
            with torch.autocast("cuda", torch.bfloat16):
                codes = model.get_codebook_indices(to_unit_float(imgs.to(device, non_blocking=True)))
            codes = codes.cpu().numpy().astype(np.uint16)
            for s in slots.unique().tolist():
                m = (slots == s).numpy()
                buffers[s][rows.numpy()[m]] = codes[m]
                remaining[s] -= int(m.sum())
                if remaining[s] == 0:
                    stem = mine[s].stem
                    keys = "\n".join(k for k, _, _ in indexes[s]) + "\n"
                    write_atomic(out / f"{stem}.keys.txt", lambda t, k=keys: t.write_text(k))
                    write_atomic(out / f"{stem}.npy", lambda t, b=buffers[s]: save_npy(t, b))
                    buffers[s] = None
            done_pages += len(codes)
            n_batches += 1
            if rank == 0 and n_batches % 20 == 0:
                print(f"[rank 0] {done_pages} pages, {done_pages / (time.time() - t0):.0f} pages/s/rank", flush=True)
    barrier()


if __name__ == "__main__":
    main()
