#!/usr/bin/env python
"""Codebook usage and token distribution of VQ-KD tokenizers on held-out pages (share of the 100 most
frequent tokens on the 50,000 VQ-KD validation pages), for several page counts.

    python scripts/vqkd/token_usage.py --out-dir runs/token_usage \
        --tokenizer BEiTv2-pub=data/external/beitv2/vqkd_encoder_base_decoder_3x768x12_clip-d5036aa7.pth \
        --tokenizer ours-L16=runs/vqkd_dit_l16/model-epoch100.pt --pages 1000,5000,10000,50000

For each N, pages come from ``VQKDEvalStream(split="val", max_pages=N)`` (90 % NDL / 10 % pdfa),
squash 224, 196 codes per page. Per (tokenizer, N): used codes (count > 0), usage = used / n_embed, entropy (bits),
perplexity = 2**entropy, share of the most frequent 1 / 10 / 100 / 1000 codes, codes covering 50 % / 90 % of the
tokens, Gini coefficient. Counts are saved as ``counts_<name>_<N>.npy``; figures: rank-frequency (linear and log-log)
and the per-code histogram at the largest N.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _common  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from vqkd.data import VQKDEvalStream, to_unit_float
from vqkd.legacy import load_vqkd_checkpoint


def stats(c: np.ndarray) -> dict:
    n = c.sum()
    p = c[c > 0] / n
    ent = float(-(p * np.log2(p)).sum())
    s = np.sort(c)[::-1] / n
    cum = np.cumsum(s)
    asc = np.sort(c).astype(np.float64)
    gini = float(1 - 2 * np.sum(np.cumsum(asc) / asc.sum()) / len(asc) + 1 / len(asc))
    return {"tokens": int(n), "used_codes": int((c > 0).sum()), "usage": float((c > 0).mean()), "entropy_bits": ent,
            "perplexity": float(2 ** ent), "top1_share": float(s[0]), "top10_share": float(cum[9]),
            "top100_share": float(cum[99]), "top1000_share": float(cum[999]),
            "codes_for_50pct": int(np.searchsorted(cum, 0.5) + 1), "codes_for_90pct": int(np.searchsorted(cum, 0.9) + 1),
            "gini": gini}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-root", default=str(_common.ROOT / "data/vqkd"))
    ap.add_argument("--pages", default="1000,5000,10000,50000")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    dev = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sizes = [int(x) for x in args.pages.split(",")]
    res: dict = {}
    for spec in args.tokenizer:
        name, path = spec.split("=", 1)
        tok = load_vqkd_checkpoint(path, dev)
        res[name] = {"path": path, "n_embed": int(tok.n_embed), "by_pages": {}}
        for n_pages in sizes:
            counts = np.zeros(tok.n_embed, dtype=np.int64)
            seen = 0
            for x in DataLoader(VQKDEvalStream(args.val_root, "val", max_pages=n_pages, rank=0, world=1),
                                batch_size=args.bs, num_workers=args.workers):
                with torch.no_grad():
                    idx = tok.get_codebook_indices(to_unit_float(x.to(dev)))
                counts += np.bincount(idx.flatten().cpu().numpy(), minlength=tok.n_embed)
                seen += x.shape[0]
            np.save(args.out_dir / f"counts_{name}_{n_pages}.npy", counts)
            res[name]["by_pages"][n_pages] = {"pages": seen, **stats(counts)}
            r = res[name]["by_pages"][n_pages]
            print(f"{name} N={n_pages} pages={seen}: used {r['used_codes']}/{tok.n_embed} ({r['usage']:.3f}) "
                  f"ppl {r['perplexity']:.0f} H {r['entropy_bits']:.2f} top1 {r['top1_share']:.3f} "
                  f"top100 {r['top100_share']:.3f} 90% in {r['codes_for_90pct']} codes gini {r['gini']:.3f}", flush=True)
        del tok
        torch.cuda.empty_cache()
    (args.out_dir / "token_usage.json").write_text(json.dumps(res, indent=2))

    big = max(sizes)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), dpi=150)
    for name in res:
        c = np.load(args.out_dir / f"counts_{name}_{big}.npy")
        s = np.sort(c)[::-1] / c.sum()
        r = np.arange(1, len(s) + 1)
        axes[0].plot(r, s, lw=1.2, label=name)
        axes[1].loglog(r[s > 0], s[s > 0], lw=1.2, label=name)
        axes[2].plot(np.arange(len(c)), c / c.sum(), lw=0.5, alpha=0.7, label=name)
    axes[0].set(title=f"Rank-frequency ({big:,} pages, linear)", xlabel="code rank", ylabel="share of tokens")
    axes[1].set(title="Rank-frequency (log-log)", xlabel="code rank", ylabel="share of tokens")
    axes[2].set(title="Share per code id", xlabel="code id", ylabel="share of tokens")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "token_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for name in res:
        ax.plot(sizes, [res[name]["by_pages"][n]["usage"] for n in sizes], "o-", label=name)
    ax.set(xscale="log", xlabel="pages", ylabel="codebook usage (used / 8192)", title="Codebook usage vs pages", ylim=(0, 1.02))
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "usage_vs_pages.png")


if __name__ == "__main__":
    main()
