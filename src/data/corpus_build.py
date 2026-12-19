"""Shared page-filtering/ingest logic for the NDL and pdfa builders."""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import Counter

from data.pdf_pages import PdfResult
from data.shard_writer import ShardWriter

# Flags of an untrusted text layer: such pages are dropped.  `low_text`
# alone is a legitimate sparse page (title, figure) and stays in the shard.
UNTRUSTED_FLAGS = frozenset({"scanned", "invisible_text", "mojibake"})
MIN_CHARS = 10
_KEY_BAD = re.compile(r"[^A-Za-z0-9_-]")


def worker_init() -> None:
    """Pool initializer: one BLAS/ORT thread per process (lesson from document-dataset)."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"


def safe_id(s: str) -> str:
    return _KEY_BAD.sub("-", s)


def page_key(src: str, doc: str, page: int) -> str:
    return f"{src}_{safe_id(doc)}_p{page:04d}"


def text_hash(lines: list[dict]) -> str:
    """sha1 of NFKC text with whitespace removed -> exact page-level dedup key."""
    t = "".join(unicodedata.normalize("NFKC", "".join(ln["text"] for ln in lines)).split())
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def ingest_pdf(res: PdfResult, *, src: str, doc: str, writer: ShardWriter | None,
               vq_writer: ShardWriter | None, seen: set[str], counts: Counter,
               keep_flagged: bool, images_only: bool = False) -> None:
    """Route every page of one PDF: drop / shard (+ optional 448 shard).

    `images_only` (VQ-KD val): keep every page, no text filters.
    """
    counts["pdfs"] += 1
    if res.status != "ok":
        counts["pdf_" + res.status.replace(":", "_")] += 1
        return
    counts["page_errors"] += res.n_page_errors
    counts["pdf_truncated"] += int(res.truncated)
    for pg in res.pages:
        counts["pages_seen"] += 1
        key = page_key(src, doc, pg.page)
        q = pg.quality
        if images_only:
            vq_writer.add(key, pg.jpgs[448])
            counts["kept"] += 1
            continue
        if q["n_chars"] < MIN_CHARS:
            counts["drop_short"] += 1
            continue
        if UNTRUSTED_FLAGS & set(q["flags"]) and not keep_flagged:
            counts["drop_flagged"] += 1
            continue
        h = text_hash(pg.lines)
        if h in seen:
            counts["drop_dup_text"] += 1
            continue
        seen.add(h)
        meta = {"key": key, "src": src, "doc": safe_id(doc), "page": pg.page, "page_size": pg.page_size,
                "text_source": "layer", "lines": pg.lines, "quality": q}
        writer.add(key, pg.jpgs[224], meta, h)
        if vq_writer is not None:
            vq_writer.add(key, pg.jpgs[448])
        counts["kept"] += 1
        counts["chars"] += q["n_chars"]
        counts["lines"] += len(pg.lines)
        for f in q["flags"]:
            counts["flag_" + f] += 1
