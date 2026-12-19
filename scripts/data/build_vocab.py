"""Count XLM-R pieces, choose the keep set and build the pruned tokenizer (DATA_FORMAT section 4).

  --step count   : tokenize lines of N train pages -> counts.npy
  --step build   : prune sentencepiece.bpe.model + tokenizer, orig_ids.npy, self-check
  --step all     : both
Needs the HF cache to hold FacebookAI/xlm-roberta-base (HF_HUB_OFFLINE=1 is fine then).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import tarfile
from pathlib import Path
from typing import Iterator

import numpy as np

from data import vocab_prune as vp

log = logging.getLogger("build_vocab")
BASE = "FacebookAI/xlm-roberta-base"
N_ORIG = 250002


def iter_pages(shard_dir: Path, split: str, n_pages: int) -> Iterator[list[str]]:
    """Line texts of up to n_pages pages, spread evenly over the shards of `split`."""
    tars = sorted(shard_dir.glob(f"{split}-*.tar"))
    if not tars:
        raise SystemExit(f"no {split}-*.tar in {shard_dir}")
    per = math.ceil(n_pages / len(tars))
    for t in tars:
        n = 0
        with tarfile.open(t) as tf:
            for m in tf:
                if m.name.endswith(".json") and n < per:
                    yield [ln["text"] for ln in json.loads(tf.extractfile(m).read())["lines"]]
                    n += 1
                if n >= per:
                    break


def count_pieces(tok, pages: Iterator[list[str]], batch: int = 4096) -> tuple[np.ndarray, int]:
    counts = np.zeros(N_ORIG, dtype=np.int64)
    buf: list[str] = []
    n_pages = 0

    def flush() -> None:
        ids = tok(buf, add_special_tokens=False)["input_ids"]
        flat = np.fromiter((i for seq in ids for i in seq), dtype=np.int64)
        counts[:] += np.bincount(flat, minlength=N_ORIG)[:N_ORIG]
        buf.clear()

    for lines in pages:
        n_pages += 1
        buf.extend(lines)
        if len(buf) >= batch:
            flush()
            if n_pages % 20000 < 50:
                log.info("counted %d pages", n_pages)
    if buf:
        flush()
    return counts, n_pages


def load_spm_proto():
    from huggingface_hub import hf_hub_download
    from sentencepiece import sentencepiece_model_pb2 as pb
    proto = pb.ModelProto()
    proto.ParseFromString(Path(hf_hub_download(BASE, "sentencepiece.bpe.model")).read_bytes())
    return proto


def backend_of(tok):
    return getattr(tok, "backend_tokenizer", None) or tok._tokenizer


def build_tokenizer(orig, orig_ids: np.ndarray, out: Path) -> None:
    """Rewrite tokenizer.json (same normalizer/pre-tokenizer) with the kept vocab only.

    Selecting by HF id from the original Unigram vocab list keeps piece strings and scores
    identical to the pruned sentencepiece model; removed pieces are re-segmented by Viterbi.
    """
    from tokenizers import Tokenizer
    tj = json.loads(backend_of(orig).to_str())
    vocab = tj["model"]["vocab"]
    assert len(vocab) == N_ORIG, f"unexpected original vocab size {len(vocab)}"
    new_vocab = [vocab[i] for i in orig_ids]
    pos = {p: i for i, (p, _) in enumerate(new_vocab)}
    tj["model"]["vocab"] = new_vocab
    tj["model"]["unk_id"] = pos["<unk>"]
    for t in tj.get("added_tokens", []):
        t["id"] = pos[t["content"]]
    pp = tj.get("post_processor") or {}
    for name, sp in pp.get("special_tokens", {}).items():
        sp["ids"] = [pos[name]]
    out.mkdir(parents=True, exist_ok=True)
    orig.save_pretrained(out)
    Tokenizer.from_str(json.dumps(tj)).save(str(out / "tokenizer.json"))


def self_check(orig, new, pages: list[list[str]]) -> dict:
    lines = [ln for p in pages for ln in p]
    sample = lines[:1000]

    def unk_rate(tok) -> float:
        ids = tok(sample, add_special_tokens=False)["input_ids"]
        n = sum(len(s) for s in ids)
        return sum(i == tok.unk_token_id for s in ids for i in s) / max(n, 1)

    def tok_per_page(tok) -> float:
        return float(np.mean([sum(len(s) for s in tok(p, add_special_tokens=False)["input_ids"]) for p in pages if p]))

    r = {"lines": len(sample), "unk_orig": unk_rate(orig), "unk_new": unk_rate(new),
         "tokens_per_page_orig": tok_per_page(orig), "tokens_per_page_new": tok_per_page(new)}
    r["passed"] = r["unk_new"] <= r["unk_orig"] + 0.001
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", choices=["count", "build", "all"], default="all")
    ap.add_argument("--shard-dir", default="data/corpus/shards")
    ap.add_argument("--out", default="data/vocab/xlmr_pruned")
    ap.add_argument("--pages", type=int, default=200_000)
    ap.add_argument("--threshold", type=int, default=3)
    ap.add_argument("--check-split", default="val", help="split used for the self-check (falls back to train)")
    ap.add_argument("--check-pages", type=int, default=200)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from transformers import AutoTokenizer
    orig = AutoTokenizer.from_pretrained(BASE)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.step in ("count", "all"):
        counts, n = count_pieces(orig, iter_pages(Path(a.shard_dir), "train", a.pages))
        np.save(out / "counts.npy", counts)
        (out / "counts_pages.json").write_text(json.dumps({"pages": n}))
        log.info("counted %d pages, %d tokens", n, counts.sum())
    if a.step in ("build", "all"):
        counts = np.load(out / "counts.npy")
        n_pages = json.loads((out / "counts_pages.json").read_text())["pages"]
        proto = load_spm_proto()
        pieces = [p.piece for p in proto.pieces]
        vp.verify_mapping(pieces, orig.get_vocab())
        keep = vp.select_keep(pieces, [p.type for p in proto.pieces], counts, a.threshold)
        orig_ids = vp.new_hf_layout(keep, len(pieces))
        vp.prune_proto(proto, keep)
        tdir = out / "tokenizer"
        build_tokenizer(orig, orig_ids, tdir)
        (tdir / "sentencepiece.bpe.model").write_bytes(proto.SerializeToString())
        np.save(out / "orig_ids.npy", orig_ids)
        new = AutoTokenizer.from_pretrained(tdir)
        v = len(orig_ids)
        assert len(new) == v and new.mask_token_id == v - 1 and (new.bos_token_id, new.pad_token_id,
               new.eos_token_id, new.unk_token_id) == (0, 1, 2, 3), "special ids broken"
        assert all(new.convert_ids_to_tokens(i) == orig.convert_ids_to_tokens(int(o))
                   for i, o in enumerate(orig_ids)), "orig_ids do not match piece strings"
        meta = {"threshold": a.threshold, "pages_counted": n_pages, "kept_size": v, "orig_size": N_ORIG}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        shard_dir = Path(a.shard_dir)
        split = a.check_split if list(shard_dir.glob(f"{a.check_split}-*.tar")) else "train"
        pages = list(iter_pages(shard_dir, split, a.check_pages))
        res = self_check(orig, new, pages)
        (out / "selfcheck.json").write_text(json.dumps(res, indent=1))
        log.info("kept %d / %d pieces; self-check %s", v, N_ORIG, res)
        if not res["passed"]:
            raise SystemExit("self-check failed: unk rate rose by more than 0.1%")


if __name__ == "__main__":
    main()
