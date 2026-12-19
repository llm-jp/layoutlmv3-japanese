"""Convert pixparse/pdfa-eng-wds tars to our shard format (src="pdfa").  See README.md "1. Page corpus".

One output shard per source tar: shard id = --shard-base + tar index (keeps ids
disjoint from the NDL shards of the same split).  Text lines and images come
from the PDF bytes with PyMuPDF, as for NDL; pages whose text layer is flagged
as untrusted are dropped (--keep-flagged keeps them).
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import multiprocessing as mp
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

from data.corpus_build import ingest_pdf, worker_init
from data.pdf_pages import PdfResult, process_pdf
from data.timeout_pool import TimeoutPool
from data.shard_writer import ShardWriter

log = logging.getLogger("build_pdfa")
REPO = "pixparse/pdfa-eng-wds"
_CFG: dict = {}


def _init(cfg: dict) -> None:
    worker_init()
    _CFG.update(cfg)


def _convert(item: tuple[str, bytes, bytes]):
    key, pdf, _ = item  # the dataset's json annotations are not used
    return key, process_pdf(pdf, max_pages=_CFG["max_pages"], sizes=_CFG["sizes"], time_budget=_CFG["time_budget"])


def iter_samples(tar_path: Path) -> Iterator[tuple[str, bytes, bytes]]:
    """Yield (key, pdf_bytes, json_bytes); members of one sample are adjacent in WebDataset tars."""
    cur: dict[str, bytes] = {}
    cur_key = None
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile() or "." not in m.name:
                continue
            key, ext = m.name.rsplit(".", 1)
            if key != cur_key:
                if cur_key is not None and {"pdf", "json"} <= cur.keys():
                    yield cur_key, cur["pdf"], cur["json"]
                cur_key, cur = key, {}
            if ext in ("pdf", "json"):
                cur[ext] = tf.extractfile(m).read()
    if cur_key is not None and {"pdf", "json"} <= cur.keys():
        yield cur_key, cur["pdf"], cur["json"]


def download(idx: int, raw_dir: Path, retries: int = 4) -> Path:
    from huggingface_hub import hf_hub_download   # lazy: needs HF_HUB_OFFLINE=0
    name = f"pdfa-eng-train-{idx:04d}.tar"
    for attempt in range(1, retries + 1):
        try:
            return Path(hf_hub_download(repo_id=REPO, repo_type="dataset", filename=name, local_dir=raw_dir))
        except Exception as e:  # noqa: BLE001 - network/HTTP errors come in many types
            log.warning("download %s failed (%d/%d): %s", name, attempt, retries, e)
            time.sleep(10 * attempt)
    raise SystemExit(f"could not download {name}")


def build_one(idx: int, a, pool) -> None:
    w = ShardWriter(Path(a.out_root) / "corpus" / "shards", a.split, a.shard_base + idx)
    vw = ShardWriter(Path(a.out_root) / "vqkd", a.split, a.shard_base + idx) if a.vqkd448 else None
    if w.is_done() and (vw is None or vw.is_done()):
        log.info("skip %s-%06d (done)", a.split, a.shard_base + idx)
        return
    tar_path = download(idx, Path(a.raw_dir))
    counts, seen, t0 = Counter(), set(), time.time()
    with w, (vw if vw is not None else contextlib.nullcontext()):
        for key, res in pool.imap(_convert, iter_samples(tar_path), on_timeout=lambda it: (it[0], PdfResult("error:timeout"))):
            ingest_pdf(res, src="pdfa", doc=key, writer=w, vq_writer=vw, seen=seen,
                       counts=counts, keep_flagged=a.keep_flagged)
            if counts["pdfs"] % 200 == 0:
                log.info("tar %d: %d docs kept=%d %.1f pages/s", idx, counts["pdfs"], counts["kept"],
                         counts["pages_seen"] / (time.time() - t0))
        w.stats = {"seconds": round(time.time() - t0, 1), **counts}
    if a.delete_raw:
        tar_path.unlink()
    log.info("done tar %d: %s", idx, dict(counts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tars", default="0:1",
                    help="source tar index range a:b (b exclusive, 0..1799), or local[a:b] = slice of the tars already in --raw-dir")
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--shard-base", type=int, default=500_000)
    ap.add_argument("--out-root", default="data")
    ap.add_argument("--raw-dir", default="data/raw/pdfa")
    ap.add_argument("--max-pages-per-pdf", type=int, default=32)
    ap.add_argument("--time-budget", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--keep-flagged", action="store_true", help="keep pages whose text layer is flagged as untrusted")
    ap.add_argument("--delete-raw", action="store_true")
    ap.add_argument("--pdf-timeout", type=float, default=300.0, help="hard per-document limit (C-level hangs)")
    ap.add_argument("--vqkd448", action="store_true", help="also write 448px copies to data/vqkd/{split}-*.tar")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Path(a.raw_dir).mkdir(parents=True, exist_ok=True)
    if a.tars.startswith("local"):
        have = sorted(int(p.stem.rsplit("-", 1)[1]) for p in Path(a.raw_dir).glob("pdfa-eng-train-*.tar"))
        sl = a.tars[len("local"):] or ":"
        lo, hi = (int(x) if x else None for x in sl.split(":"))
        indices = have[lo:hi]
    else:
        lo, hi = (int(x) for x in a.tars.split(":"))
        indices = list(range(lo, hi))
    cfg = {"max_pages": a.max_pages_per_pdf, "time_budget": a.time_budget,
           "sizes": (224, 448) if a.vqkd448 else (224,)}
    pool = TimeoutPool(a.workers, a.pdf_timeout, _init, (cfg,))
    for idx in indices:
        build_one(idx, a, pool)


if __name__ == "__main__":
    main()
