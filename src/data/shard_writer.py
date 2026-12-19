"""Atomic, resumable tar shard writer (DATA_FORMAT section 1 / 3).

Commit order: tar tmp -> os.replace(tar) -> idx.tsv -> stats.json -> .done last.
A shard is complete iff `.done` exists; anything else is rebuilt from scratch.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path


def shard_paths(out_dir: Path, split: str, shard: int) -> dict[str, Path]:
    stem = f"{split}-{shard:06d}"
    return {k: Path(out_dir) / f"{stem}.{ext}" for k, ext in
            (("tar", "tar"), ("idx", "idx.tsv"), ("done", "done"), ("stats", "stats.json"))}


def _atomic_write(path: Path, data: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


class ShardWriter:
    """Use as a context manager; commits on clean exit, discards the tmp tar on error.

    `add(key, jpg, meta, text_hash)`: `meta` None -> image-only shard (VQ-KD).
    Set `.stats` before leaving the `with` block to persist counters.
    """

    def __init__(self, out_dir: Path, split: str, shard: int) -> None:
        self.p = shard_paths(out_dir, split, shard)
        self.p["tar"].parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.p["tar"].with_name(self.p["tar"].name + ".tmp")
        self.rows: list[str] = []
        self.stats: dict = {}
        self._tf: tarfile.TarFile | None = None

    def is_done(self) -> bool:
        return self.p["done"].exists()

    def __len__(self) -> int:
        return len(self.rows)

    def __enter__(self) -> "ShardWriter":
        self.p["done"].unlink(missing_ok=True)  # a rewrite interrupted after os.replace must not look finished
        self._tf = tarfile.open(self.tmp, "w")
        return self

    def _member(self, name: str, data: bytes) -> None:
        ti = tarfile.TarInfo(name)
        ti.size, ti.mtime = len(data), 0     # fixed mtime -> reproducible tars
        self._tf.addfile(ti, io.BytesIO(data))

    def add(self, key: str, jpg: bytes, meta: dict | None = None, text_hash: str = "") -> None:
        self._member(f"{key}.jpg", jpg)
        if meta is None:
            self.rows.append(f"{key}\t0\t0\t-\t-")
            return
        self._member(f"{key}.json", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        q = meta.get("quality", {})
        self.rows.append(f"{key}\t{len(meta['lines'])}\t{q.get('n_chars', 0)}\t{meta['text_source']}\t{text_hash}")

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._tf.close()
        if exc_type is not None:
            self.tmp.unlink(missing_ok=True)
            return False
        os.replace(self.tmp, self.p["tar"])
        _atomic_write(self.p["idx"], "".join(r + "\n" for r in self.rows))
        _atomic_write(self.p["stats"], json.dumps({**self.stats, "n_samples": len(self.rows)}, indent=1))
        _atomic_write(self.p["done"], f"{len(self.rows)}\n")
        return False
