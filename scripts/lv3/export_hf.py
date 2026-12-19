#!/usr/bin/env python
"""Export a pretraining checkpoint to a stock-HF directory and verify the round trip.

    python scripts/lv3/export_hf.py --ckpt runs/<run>/checkpoints/step_0500000 --out exports/lv3-ja-base
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lv3.export import export_hf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer_dir", type=Path, default=ROOT / "data/vocab/xlmr_pruned/tokenizer")
    ap.add_argument("--no_verify", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(export_hf(args.ckpt, args.out, args.tokenizer_dir, not args.no_verify), indent=2))


if __name__ == "__main__":
    main()
