"""Deterministic PDF sampling, cheap exact-duplicate removal and shard planning for NDL.

Plan = one shuffled, de-duplicated PDF list cut into consecutive blocks:
val shards, then (optional) VQ-KD-val shards, then train shards.  Splitting is
by PDF, so no PDF appears in two splits.  Page counts are unknown until a PDF is
opened, so each shard owns a fixed number of PDFs (`pdfs_per_shard`) and writes
whatever pages survive; shards end up near, not exactly, 10,000 pages.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Callable, Iterable

HASH_BYTES = 1 << 20


def read_inventory(tsv: Path) -> list[tuple[str, int]]:
    rows = []
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            rel, size = line.rstrip("\n").split("\t")[:2]
            rows.append((rel, int(size)))
    return sorted(rows)          # canonical order -> shuffle depends only on the seed


def quick_hash(args: tuple[str, str, int]) -> str | None:
    """md5 of first 1 MB + last 1 MB + size (cheap proxy for byte-identical files)."""
    root, rel, size = args
    try:
        with open(Path(root) / rel, "rb") as f:
            head = f.read(HASH_BYTES)
            tail = b""
            if size > 2 * HASH_BYTES:
                f.seek(-HASH_BYTES, 2)
                tail = f.read(HASH_BYTES)
        return hashlib.md5(head + tail).hexdigest() + f"-{size}"
    except OSError:
        return None


def load_md5_index(paths: Iterable[Path]) -> dict[str, str]:
    """id (9-digit file stem) -> md5 from the mirror's info.NNN.log.tsv files.

    Columns (observed 2026-10-30): pid, url, crawl date, expected md5, id, status, downloaded md5, time.
    The downloaded md5 (col 7) is the one that matches the bytes on disk.
    """
    md5: dict[str, str] = {}
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) >= 7 and c[6]:
                    md5[c[4]] = c[6]
    return md5


def dedupe_take(rows: list[tuple[str, int]], n_needed: int, root: str, seed: int,
                map_fn: Callable = map, chunk: int = 4096,
                md5: dict[str, str] | None = None) -> tuple[list[str], dict]:
    """Walk the seeded shuffle, hash chunk-wise (map_fn may be Pool.map), keep first of each hash.

    With `md5` (from load_md5_index) the index md5 + size is the key and no file is read;
    PDFs missing from the index fall back to quick_hash.
    """
    order = list(rows)
    random.Random(seed).shuffle(order)
    seen: set[str] = set()
    keep: list[str] = []
    n_dup = n_unreadable = n_hashed = 0
    for i in range(0, len(order), chunk):
        part = order[i:i + chunk]
        known = {r: f"{md5[Path(r).stem]}-{s}" for r, s in part if md5 and Path(r).stem in md5}
        todo = [(root, r, s) for r, s in part if r not in known]
        hashed = dict(zip((t[1] for t in todo), map_fn(quick_hash, todo))) if todo else {}
        for (rel, _), h in ((p, known.get(p[0], hashed.get(p[0]))) for p in part):
            n_hashed += 1
            if h is None:
                n_unreadable += 1
            elif h in seen:
                n_dup += 1
            else:
                seen.add(h)
                keep.append(rel)
        if len(keep) >= n_needed:
            break
    return keep[:n_needed], {"hashed": n_hashed, "duplicates": n_dup, "unreadable": n_unreadable,
                             "inventory": len(rows), "short": max(0, n_needed - len(keep))}


def make_plan(pdfs: list[str], shards_per_split: dict[str, int], pdfs_per_shard: int) -> list[dict]:
    """Cut `pdfs` into consecutive blocks following the order of `shards_per_split`."""
    plan, pos = [], 0
    for split, n in shards_per_split.items():
        for shard in range(n):
            plan.append({"split": split, "shard": shard, "start": pos, "end": pos + pdfs_per_shard})
            pos += pdfs_per_shard
    return plan


def shard_pdfs(pdfs: Iterable[str], entry: dict) -> list[str]:
    return list(pdfs)[entry["start"]:entry["end"]]
