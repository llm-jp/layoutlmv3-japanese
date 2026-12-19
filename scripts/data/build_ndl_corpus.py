"""Build NDL page shards (DATA_FORMAT 1/3).  See README.md "1. Page corpus".

Phases: (1) plan (seeded shuffle, cheap-hash dedupe, split by PDF, shard->PDF blocks;
saved to --plan and reused, so jobs agree), (2) build the shards in --shards a:b.
Run `--plan-only` once before launching parallel jobs.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

from data import ndl_plan
from data.corpus_build import ingest_pdf, worker_init
from data.pdf_pages import PdfResult, process_pdf
from data.timeout_pool import TimeoutPool
from data.shard_writer import ShardWriter

log = logging.getLogger("build_ndl")
_CFG: dict = {}


def _init(cfg: dict) -> None:
    worker_init()
    _CFG.update(cfg)


def _work(rel: str):
    return process_pdf(Path(_CFG["root"]) / rel, max_pages=_CFG["max_pages"], sizes=_CFG["sizes"],
                       time_budget=_CFG["time_budget"])


def get_plan(a, pool) -> dict:
    params = {"seed": a.seed, "train_pages": a.train_pages, "val_pages": a.val_pages,
              "vqkd_val_pages": a.vqkd_val_pages, "pdfs_per_shard": a.pdfs_per_shard,
              "pages_per_shard": a.pages_per_shard, "inventory": str(a.inventory)}
    path = Path(a.plan)
    if path.exists() and not a.replan:
        plan = json.loads(path.read_text())
        if plan["params"] != params:
            raise SystemExit(f"{path} was made with different params; use --replan.\n{plan['params']}\n{params}")
        return plan
    n = {"val": math.ceil(a.val_pages / a.pages_per_shard),
         "vqval": math.ceil(a.vqkd_val_pages / a.pages_per_shard),
         "train": math.ceil(a.train_pages / a.pages_per_shard)}
    rows = ndl_plan.read_inventory(Path(a.inventory))
    md5 = ndl_plan.load_md5_index(sorted(Path(a.md5_index_dir).glob("info.*.tsv"))) if a.md5_index_dir else None
    pdfs, stats = ndl_plan.dedupe_take(rows, sum(n.values()) * a.pdfs_per_shard, a.root, a.seed, pool.map, md5=md5)
    stats["md5_index_entries"] = len(md5) if md5 else 0
    if stats["short"]:
        log.warning("inventory too small: %d PDFs short of the target", stats["short"])
    shards = ndl_plan.make_plan(pdfs, n, a.pdfs_per_shard)
    plan = {"params": params, "stats": stats, "shards_per_split": n, "pdfs": pdfs, "shards": shards}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(plan))
    os.replace(tmp, path)
    log.info("plan written: %s", {**stats, "shards": n})
    return plan


def build_shard(entry: dict, pdfs: list[str], a, pool) -> None:
    split = entry["split"]
    images_only = split == "vqval"
    corpus_split = None if images_only else split
    vq_split = "val" if images_only else ("train" if split == "train" and a.vqkd448 else None)
    out = Path(a.out_root)
    cw = None if corpus_split is None else ShardWriter(out / "corpus" / "shards", corpus_split, entry["shard"])
    vw = None if vq_split is None else ShardWriter(out / "vqkd", vq_split, entry["shard"])
    if all(w is None or w.is_done() for w in (cw, vw)):
        log.info("skip %s-%06d (done)", split, entry["shard"])
        return
    counts, seen = Counter(), set()
    t0 = time.time()
    with (_Null() if cw is None else cw) as cw_, (_Null() if vw is None else vw) as vw_:
        for i, (rel, res) in enumerate(zip(pdfs, pool.imap(_work, pdfs, on_timeout=lambda rel: PdfResult("error:timeout"))), 1):
            stem = Path(rel).stem
            ingest_pdf(res, src="ndl", doc=stem, writer=cw_, vq_writer=vw_, seen=seen,
                       counts=counts, keep_flagged=a.keep_flagged, images_only=images_only)
            if i % 100 == 0:
                log.info("%s-%06d %d/%d pdfs kept=%d %.1f pages/s %s", split, entry["shard"], i, len(pdfs),
                         counts["kept"], counts["pages_seen"] / (time.time() - t0), dict(counts))
        stats = {"seconds": round(time.time() - t0, 1), **counts}
        for w in (cw_, vw_):
            if w is not None:
                w.stats = stats
    log.info("done %s-%06d: %s", split, entry["shard"], dict(counts))


class _Null:
    """Stand-in for a writer that is not needed (keeps the `with` statement flat)."""
    def __enter__(self): return None
    def __exit__(self, *exc): return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", default="data/inventory/ndl_mirror/pdfs.tsv")
    ap.add_argument("--root", default=os.environ.get("NDL_PDF_ROOT"))
    ap.add_argument("--out-root", default="data")
    ap.add_argument("--plan", default="data/corpus/ndl_plan.json")
    ap.add_argument("--seed", type=int, default=199)
    ap.add_argument("--train-pages", type=int, default=21_000_000)
    ap.add_argument("--val-pages", type=int, default=20_000)
    ap.add_argument("--vqkd-val-pages", type=int, default=0, help="extra PDF-disjoint pages, 448px only")
    ap.add_argument("--pages-per-shard", type=int, default=10_000)
    ap.add_argument("--pdfs-per-shard", type=int, default=1300)
    ap.add_argument("--max-pages-per-pdf", type=int, default=32)
    ap.add_argument("--time-budget", type=float, default=120.0, help="seconds per PDF")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--split", choices=["train", "val", "vqval"], default="train")
    ap.add_argument("--shards", default="0:1", help="shard range a:b (b exclusive) within --split")
    ap.add_argument("--keep-flagged", action="store_true", help="keep pages whose text layer is flagged as untrusted (default: drop)")
    ap.add_argument("--vqkd448", action="store_true", help="also write 448px images of train pages to data/vqkd")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--pdf-timeout", type=float, default=300.0, help="hard per-PDF limit; the worker is killed (C-level hangs)")
    ap.add_argument("--replan", action="store_true")
    ap.add_argument("--md5-index-dir", default=os.environ.get("NDL_MD5_INDEX_DIR", ""),
                    help="dir with info.*.tsv download logs (md5 per PDF id); empty = hash the files instead")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.root:
        raise SystemExit("--root or $NDL_PDF_ROOT required")

    sizes = (448,) if a.split == "vqval" else ((224, 448) if a.vqkd448 and a.split == "train" else (224,))
    cfg = {"root": a.root, "max_pages": a.max_pages_per_pdf, "sizes": sizes, "time_budget": a.time_budget}
    with mp.get_context("spawn").Pool(a.workers, _init, (cfg,)) as pool:
        plan = get_plan(a, pool)
    if a.plan_only:
        return
    tpool = TimeoutPool(a.workers, a.pdf_timeout, _init, (cfg,))
    lo, hi = (int(x) for x in a.shards.split(":"))
    for entry in plan["shards"]:
        if entry["split"] == a.split and lo <= entry["shard"] < hi:
            build_shard(entry, plan["pdfs"][entry["start"]:entry["end"]], a, tpool)


if __name__ == "__main__":
    main()
