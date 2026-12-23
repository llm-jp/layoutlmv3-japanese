#!/usr/bin/env python
"""Fine-tune LayoutLMv3 for relation extraction on Japanese XFUND.

A biaffine classifier scores each question–answer pair using the first subword
of each gold entity and its type embedding. For overlapping windows, select
the occurrence farthest from a window edge. The default run uses 2,000 steps
with eight examples per batch. Evaluation uses micro F1 over links across examples.

With the default --protocol chunk, as in the LayoutXLM reference implementation, each page is cut into
consecutive 510-subword chunks that are trained and evaluated as independent examples; a link counts only if
both of its entities lie in the same chunk. --protocol page uses whole pages and all question-answer pairs
of a page.

By default, select the learning rate on a 70/30 split of training documents,
then refit on all training documents and evaluate on the held-out test split.
Use --lr to skip selection and --save_dir to keep the final models.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from torch import nn  # noqa: E402
from transformers import AutoTokenizer, LayoutLMv3Model  # noqa: E402

from finetune_ser import autocast_context, build_optimizer, summarize, to_device  # noqa: E402
from lv3.re_data import ENT_TYPES, candidates, gold_relations, relation_prf  # noqa: E402
from lv3.ser_data import encode_doc, load_docs, pad_batch, window_arrays  # noqa: E402

logger = logging.getLogger("lv3.re")


class REModel(nn.Module):
    def __init__(self, model_dir: str):
        super().__init__()
        self.backbone = LayoutLMv3Model.from_pretrained(model_dir)
        h, p = self.backbone.config.hidden_size, self.backbone.config.hidden_dropout_prob
        self.ent_emb = nn.Embedding(len(ENT_TYPES), h)
        ffn = lambda: nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(p))  # noqa: E731
        self.head_ffn, self.tail_ffn = ffn(), ffn()
        self.bilinear = nn.Bilinear(h // 2, h // 2, 2, bias=False)
        self.linear = nn.Linear(h, 2)

    @classmethod
    def from_finetuned(cls, directory: str | Path) -> REModel:
        """Restore a backbone and its trained relation head from a seed directory."""
        from safetensors.torch import load_file

        model = cls(str(directory))
        head = load_file(Path(directory) / "relation_head.safetensors")
        expected = {k for k in model.state_dict() if not k.startswith("backbone.")}
        if set(head) != expected:
            raise ValueError("Unexpected or missing relation head parameters")
        model.load_state_dict(head, strict=False)
        return model.eval()

    def forward(self, batch: dict, owner: list[np.ndarray], pairs: list[list[tuple[int, int]]]) -> list[torch.Tensor]:
        """``owner[d]``: [P,2] (window row in the batch, position in the window incl. <s>) of page d's candidate pieces,
        heads first then tails, so page d's candidate i uses rows i and len(pairs[d]) + i."""
        hid = self.backbone(**batch).last_hidden_state
        out = []
        for o, pr in zip(owner, pairs):
            o = torch.as_tensor(o, device=hid.device)
            vec = hid[o[:, 0], o[:, 1]].float()
            n = len(pr)
            q = self.ent_emb.weight[ENT_TYPES["question"]].expand(n, -1)
            a = self.ent_emb.weight[ENT_TYPES["answer"]].expand(n, -1)
            hh = self.head_ffn(torch.cat([vec[:n], q], -1))
            tt = self.tail_ffn(torch.cat([vec[n:], a], -1))
            out.append(self.bilinear(hh, tt) + self.linear(torch.cat([hh, tt], -1)))
        return out


def piece_owner(windows: list[tuple[int, int]], t: int) -> tuple[int, int]:
    """(window index, position incl. <s>) of piece ``t``: the window where it is farthest from the edge, earlier on ties."""
    best = (-1, 0, 0)
    for w, (s, e) in enumerate(windows):
        if s <= t < e:
            m = min(t - s, e - 1 - t)
            if m > best[0]:
                best = (m, w, t - s + 1)
    return best[1], best[2]


def make_page(doc, enc) -> dict:
    pairs = candidates(doc, enc)
    gold = gold_relations(doc)
    return {"name": doc.name, "enc": enc, "pairs": pairs, "gold": gold,
            "labels": np.array([p in gold for p in pairs], np.int64),
            "own": [piece_owner(enc.windows, enc.ent_first[i]) for i in [h for h, _ in pairs] + [t for _, t in pairs]]}


def chunk_pages(page: dict, size: int = 510) -> list[dict]:
    """Split a page into consecutive ``size``-subword chunks. Each chunk keeps the entities that lie inside it
    (end exclusive, ``start >= c0`` and ``end < c0 + size``) and the candidate and gold pairs of kept entities."""
    enc, n = page["enc"], len(page["enc"].ids)
    first = sorted(enc.ent_first.items(), key=lambda kv: kv[1])
    span = {e: (f, first[i + 1][1] if i + 1 < len(first) else n) for i, (e, f) in enumerate(first)}
    out = []
    for c0 in range(0, n, size):
        keep = {e for e, (a, b) in span.items() if c0 <= a < c0 + size and c0 <= b < c0 + size}
        pairs = [pr for pr in page["pairs"] if pr[0] in keep and pr[1] in keep]
        gold = {pr for pr in page["gold"] if pr[0] in keep and pr[1] in keep}
        ce = dataclasses.replace(enc, windows=[(c0, min(c0 + size, n))])
        out.append({"name": f"{page['name']}_{c0 // size}", "enc": ce, "pairs": pairs, "gold": gold,
                    "labels": np.array([p in gold for p in pairs], np.int64),
                    "own": [piece_owner(ce.windows, enc.ent_first[i]) for i in [h for h, _ in pairs] + [t for _, t in pairs]]})
    return out


def page_batch(pages: list[dict], tok, device):
    wins, owner, row = [], [], 0
    for pg in pages:
        enc = pg["enc"]
        wins += [window_arrays(enc, sp, tok.bos_token_id, tok.eos_token_id) for sp in enc.windows]
        owner.append(np.array([(row + w, pos) for w, pos in pg["own"]], np.int64).reshape(-1, 2))
        row += len(enc.windows)
    b = to_device(pad_batch(wins, tok.pad_token_id), device)
    b.pop("labels")
    return b, owner


def split_windows(pages: list[dict], max_windows: int) -> list[list[dict]]:
    """Consecutive groups of pages with at most ``max_windows`` windows each (a longer page is a group of its own);
    ``max_windows`` 0 = one group."""
    if not max_windows:
        return [pages]
    groups, n = [[]], 0
    for pg in pages:
        w = len(pg["enc"].windows)
        if groups[-1] and n + w > max_windows:
            groups.append([])
            n = 0
        groups[-1].append(pg)
        n += w
    return groups


@torch.no_grad()
def evaluate(model, pages, tok, device, bs: int = 4, max_windows: int = 0) -> dict:
    model.eval()
    pred = []
    for chunk in (c for i in range(0, len(pages), bs) for c in split_windows(pages[i:i + bs], max_windows)):
        b, owner = page_batch(chunk, tok, device)
        with autocast_context(device):
            logits = model(b, owner, [p["pairs"] for p in chunk])
        for pg, lg in zip(chunk, logits):
            yes = lg.argmax(-1).cpu().numpy() == 1 if len(pg["pairs"]) else np.zeros(0, bool)
            pred.append({pr for pr, y in zip(pg["pairs"], yes) if y})
    model.train()
    return relation_prf(pred, [p["gold"] for p in pages])


def train_run(args, tok, train_pages, eval_pages, lr: float, seed: int, device, *, save: bool = False) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = REModel(args.model_dir).to(device).train()
    items = [p for p in train_pages if p["pairs"]]
    if not items:
        raise ValueError("No training pages with question–answer pairs. Check --data_root.")
    opt, sched = build_optimizer(model, args, lr)
    rng, order, t0, loss = np.random.default_rng(seed), [], time.time(), None
    for step in range(args.steps):
        if len(order) < args.bs:
            order += rng.permutation(len(items)).tolist()
        idx, order = order[:args.bs], order[args.bs:]
        pages = [items[i] for i in idx]
        n_cand, loss = sum(len(p["pairs"]) for p in pages), 0.0
        for chunk in split_windows(pages, args.max_windows):  # gradient accumulation; = mean CE over the step's candidates
            b, owner = page_batch(chunk, tok, device)
            with autocast_context(device):
                logits = model(b, owner, [p["pairs"] for p in chunk])
            y = torch.as_tensor(np.concatenate([p["labels"] for p in chunk]), device=device)
            part = nn.functional.cross_entropy(torch.cat(logits).float(), y, reduction="sum") / n_cand
            part.backward()
            loss += part.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if args.log_every and (step + 1) % args.log_every == 0:
            logger.info("step %d loss %.4f", step + 1, float(loss))
    res = evaluate(model, eval_pages, tok, device, max_windows=args.max_windows)
    if save and args.save_dir is not None:
        dest = args.save_dir / f"seed-{seed}"
        dest.mkdir(parents=True, exist_ok=False)
        tok.save_pretrained(dest)
        model.backbone.save_pretrained(dest)
        head = {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}
        save_file(head, dest / "relation_head.safetensors")
        res["model_path"] = str(dest)
    res.update(lr=lr, seed=seed, final_train_loss=float(loss), seconds=time.time() - t0)
    logger.info("lr %g seed %d: RE F1 %.4f (P %.4f R %.4f, loss %.4f, %.0fs)", lr, seed, res["f1"], res["precision"], res["recall"],
                res["final_train_loss"], res["seconds"])
    return res


def page_stats(pages: list[dict]) -> dict:
    n_gold = sum(len(p["gold"]) for p in pages)
    n_pos = int(sum(p["labels"].sum() for p in pages))
    return {"pages": len(pages), "gold_relations": n_gold, "gold_in_candidates": n_pos,
            "candidates": sum(len(p["pairs"]) for p in pages), "pages_without_candidates": sum(not p["pairs"] for p in pages)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--dataset", choices=["xfund_ja"], default="xfund_ja")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data_root", type=Path, default=None)
    ap.add_argument("--lrs", default="1e-5,2e-5,3e-5,5e-5")
    ap.add_argument("--lr", type=float, default=None, help="skip tuning and use this lr for the refit")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=8, help="examples (chunks or pages) per step")
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--val_frac", type=float, default=0.3)
    ap.add_argument("--val_seed", type=int, default=42)
    ap.add_argument("--tune_seeds", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tune_only", action="store_true", help="stop after the lr grid; the test split is not evaluated")
    ap.add_argument("--log_every", type=int, default=0)
    ap.add_argument("--protocol", choices=["chunk", "page"], default="chunk", help="chunk: 510-subword chunks as "
                    "independent examples, as in the LayoutXLM reference implementation (default); page: whole pages")
    ap.add_argument("--max_windows", type=int, default=0, help="windows per forward pass (gradient accumulation to save "
                    "memory); 0 = all pages of a step at once")
    ap.add_argument("--save_dir", type=Path, help="save each final model under this directory, one subdirectory per seed")
    args = ap.parse_args()
    if args.tune_only and (args.lr is not None or args.save_dir is not None):
        ap.error("--tune_only cannot be combined with --lr or --save_dir")
    if min(args.steps, args.bs, args.seeds, args.tune_seeds) < 1:
        ap.error("steps, batch size and seed counts must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    joiner = ""
    pages = {}
    for s in ("train", "test"):
        pages[s] = []
        for d in load_docs(args.dataset, s, args.data_root):
            enc = encode_doc(d, tok, joiner)
            if enc:
                pages[s].append(make_page(d, enc))
            elif gold_relations(d):
                raise RuntimeError(f"{d.name}: gold relations but no pieces")
    stats = {s: page_stats(v) for s, v in pages.items()}
    logger.info("RE data: %s", json.dumps(stats))

    order = list(range(len(pages["train"])))  # same tuning split as finetune_ser.py (page order and seed)
    random.Random(args.val_seed).shuffle(order)
    n_val = round(args.val_frac * len(order))
    val_pages = [pages["train"][i] for i in sorted(order[:n_val])]
    sub_pages = [pages["train"][i] for i in sorted(order[n_val:])]
    if args.protocol == "chunk":  # after the document-level split, so no page is on both sides
        chunk = lambda ps: [c for p in ps for c in chunk_pages(p)]  # noqa: E731
        val_pages, sub_pages = chunk(val_pages), chunk(sub_pages)
        pages = {s: chunk(v) for s, v in pages.items()}
        stats["chunks"] = {s: page_stats(v) for s, v in pages.items()}
        logger.info("RE chunks: %s", json.dumps(stats["chunks"]))
    result: dict = {"model_dir": args.model_dir, "dataset": args.dataset, "task": "re", "args": {k: str(v) for k, v in vars(args).items()},
                    "data": stats, "n_tune_train": len(sub_pages), "n_val": len(val_pages)}

    best_lr = args.lr
    if best_lr is None:
        tuning = []
        for lr in (float(x) for x in args.lrs.split(",")):
            runs = [train_run(args, tok, sub_pages, val_pages, lr, 1000 + s, device) for s in range(args.tune_seeds)]
            tuning.append({"lr": lr, "val_f1_mean": float(np.mean([r["f1"] for r in runs])), "runs": runs})
        best_lr = max(tuning, key=lambda t: (t["val_f1_mean"], -t["lr"]))["lr"]
        result["tuning"] = tuning
    result["best_lr"] = best_lr
    if not args.tune_only:
        result["refit_test"] = {"lr": best_lr, **summarize([train_run(args, tok, pages["train"], pages["test"], best_lr, 42 + s, device, save=True)
                                                             for s in range(args.seeds)])}
        logger.info("test RE F1 (refit, lr %g): %.4f +- %.4f", best_lr, result["refit_test"]["mean"], result["refit_test"]["std"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
