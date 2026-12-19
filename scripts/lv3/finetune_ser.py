#!/usr/bin/env python
"""Fine-tune LayoutLMv3 for semantic entity recognition on FUNSD or Japanese XFUND.

The default run uses 1,000 steps with 16 windows per batch. Evaluation uses
entity-level micro F1 over headers, questions and answers. See lv3.ser_data
for the labeling and windowing rules.

By default, select the learning rate on a 70/30 split of training documents,
then refit on all training documents and evaluate on the held-out test split.
Use --lr to skip selection and --save_dir to keep the final models.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score  # noqa: E402
from transformers import AutoTokenizer, LayoutLMv3ForTokenClassification  # noqa: E402

from lv3.modeling import normalize_pixels  # noqa: E402
from lv3.ser_data import (LABELS, L2I, encode_doc, load_docs, merge_window_predictions, pad_batch,  # noqa: E402
                          truncation_stats, window_arrays, word_predictions)

logger = logging.getLogger("lv3.ser")


def autocast_context(device):
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)


def build_optimizer(model, args, lr):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        group = decay if param.ndim > 1 and "LayerNorm" not in name else no_decay
        group.append(param)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)
    warm = max(1, int(args.warmup_ratio * args.steps))

    def scale(step):
        if step >= args.steps:
            return 0.0
        if step < warm:
            return (step + 1) / warm
        return (args.steps - step) / (args.steps - warm)

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, scale)


def to_device(batch: dict, device) -> dict:
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "pixel_values"}
    out["pixel_values"] = normalize_pixels(batch["pixel_values"].to(device), torch.float32)
    return out


@torch.no_grad()
def evaluate(model, docs, tok, device, bs: int = 8) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for d in docs:
        wins = [window_arrays(d, sp, tok.bos_token_id, tok.eos_token_id) for sp in d.windows]
        parts = []
        for i in range(0, len(wins), bs):
            chunk = wins[i:i + bs]
            b = to_device(pad_batch(chunk, tok.pad_token_id), device)
            b.pop("labels")
            with autocast_context(device):
                pred = model(**b).logits.argmax(-1).cpu().numpy()
            parts += [(w["span"], pred[k, 1:1 + w["span"][1] - w["span"][0]]) for k, w in enumerate(chunk)]
        y_pred.append(word_predictions(d, merge_window_predictions(len(d.ids), parts)))
        y_true.append(d.word_gold)
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {"f1": f1_score(y_true, y_pred), "precision": precision_score(y_true, y_pred), "recall": recall_score(y_true, y_pred),
            "per_type_f1": {k: v["f1-score"] for k, v in rep.items() if k in ("HEADER", "QUESTION", "ANSWER")}}


def train_run(args, tok, train_docs, eval_docs, lr: float, seed: int, device, *, save: bool = False) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.model_dir, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I).to(device).train()
    items = [window_arrays(d, sp, tok.bos_token_id, tok.eos_token_id) for d in train_docs for sp in d.windows]
    opt, sched = build_optimizer(model, args, lr)
    rng, order, t0, loss = np.random.default_rng(seed), [], time.time(), None
    for step in range(args.steps):
        if len(order) < args.bs:
            order += rng.permutation(len(items)).tolist()
        idx, order = order[:args.bs], order[args.bs:]
        b = to_device(pad_batch([items[i] for i in idx], tok.pad_token_id), device)
        with autocast_context(device):
            loss = model(**b).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
    res = evaluate(model, eval_docs, tok, device)
    if save and args.save_dir is not None:
        dest = args.save_dir / f"seed-{seed}"
        dest.mkdir(parents=True, exist_ok=False)
        tok.save_pretrained(dest)
        model.save_pretrained(dest)
        res["model_path"] = str(dest)
    res.update(lr=lr, seed=seed, final_train_loss=loss.detach().item(), seconds=time.time() - t0)
    logger.info("lr %g seed %d: F1 %.4f (loss %.4f, %.0fs)", lr, seed, res["f1"], res["final_train_loss"], res["seconds"])
    return res


def summarize(runs: list[dict]) -> dict:
    f1 = [r["f1"] for r in runs]
    return {"per_seed_f1": f1, "mean": float(np.mean(f1)), "std": float(np.std(f1, ddof=1)) if len(f1) > 1 else 0.0, "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="Hugging Face model ID or local directory")
    ap.add_argument("--dataset", choices=["funsd", "xfund_ja"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data_root", type=Path, default=None, help="override FUNSD dataset dir / XFUND-ja dir")
    ap.add_argument("--lrs", default="1e-5,2e-5,3e-5,5e-5")
    ap.add_argument("--lr", type=float, default=None, help="skip tuning and use this lr for the refit")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--val_frac", type=float, default=0.3)
    ap.add_argument("--val_seed", type=int, default=42)
    ap.add_argument("--tune_seeds", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tune_only", action="store_true", help="stop after the lr grid; the test split is not evaluated")
    ap.add_argument("--save_dir", type=Path, help="save each final model under this directory, one subdirectory per seed")
    args = ap.parse_args()
    if args.tune_only and (args.lr is not None or args.save_dir is not None):
        ap.error("--tune_only cannot be combined with --lr or --save_dir")
    if min(args.steps, args.bs, args.seeds, args.tune_seeds) < 1:
        ap.error("steps, batch size and seed counts must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    joiner = " " if args.dataset == "funsd" else ""
    enc = {}
    for split in ("train", "test"):
        docs = load_docs(args.dataset, split, args.data_root)
        encoded = (encode_doc(doc, tok, joiner) for doc in docs)
        enc[split] = [doc for doc in encoded if doc is not None]
        if not enc[split]:
            raise ValueError(f"No usable {split} documents for {args.dataset}. Check --data_root.")
    stats = {s: truncation_stats(v) for s, v in enc.items()}
    logger.info("truncation stats: %s", json.dumps(stats))

    order = list(range(len(enc["train"])))
    random.Random(args.val_seed).shuffle(order)
    n_val = round(args.val_frac * len(order))
    val_docs = [enc["train"][i] for i in sorted(order[:n_val])]
    sub_docs = [enc["train"][i] for i in sorted(order[n_val:])]
    result: dict = {"model_dir": args.model_dir, "dataset": args.dataset, "args": {k: str(v) for k, v in vars(args).items()},
                    "truncation": stats, "n_train": len(enc["train"]), "n_test": len(enc["test"]), "n_tune_train": len(sub_docs), "n_val": len(val_docs)}

    best_lr = args.lr
    if best_lr is None:
        tuning = []
        for lr in (float(x) for x in args.lrs.split(",")):
            runs = [train_run(args, tok, sub_docs, val_docs, lr, 1000 + s, device) for s in range(args.tune_seeds)]
            tuning.append({"lr": lr, "val_f1_mean": float(np.mean([r["f1"] for r in runs])), "runs": runs})
        best_lr = max(tuning, key=lambda t: (t["val_f1_mean"], -t["lr"]))["lr"]
        result["tuning"] = tuning
    result["best_lr"] = best_lr
    if args.tune_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        return
    result["refit_test"] = {"lr": best_lr, **summarize([train_run(args, tok, enc["train"], enc["test"], best_lr, 42 + s, device, save=True) for s in range(args.seeds)])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    logger.info("test F1 (refit, lr %g): %.4f +- %.4f", best_lr, result["refit_test"]["mean"], result["refit_test"]["std"])


if __name__ == "__main__":
    main()
