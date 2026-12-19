"""FUNSD / XFUND(ja) semantic entity recognition data.

Conventions (all consistent with pretraining, see ``data.py``):
* the text of an entity (segment) is tokenized as ONE string, like a pretraining line; every piece gets the entity box,
  normalized to 0-1000 (``round(1000 * x / size)``, clamped); <s>/</s> get box [0,0,0,0];
* the page image is squashed to 224x224; pixels stay uint8 (mean/std 0.5 normalization happens on the GPU);
* evaluation unit = the annotation word. Labels are BIO per word (B for the first word of an entity, I for the rest;
  ``other`` -> O); a word is labeled on its FIRST sub-token (all other sub-tokens -100). Japanese pieces can span
  several one-character annotation words: such a word has no token of its own and inherits its covering token's
  prediction (I-X if that prediction is not O) at evaluation time;
* pages longer than 510 pieces are split into windows of 510 pieces with a 128-piece overlap.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

LABELS = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]
L2I = {name: i for i, name in enumerate(LABELS)}
ROOT = Path(__file__).resolve().parents[2]
FUNSD_DIR = ROOT / "data/eval/funsd"  # scripts/download_assets.sh
XFUND_DIR = ROOT / "data/eval/xfund_ja"
MAX_CONTENT, OVERLAP = 510, 128
IGNORE = -100


@dataclass
class Entity:
    label: str  # header | question | answer | other
    box: list[int]
    words: list[tuple[str, list[int]]]
    id: int = -1  # annotation id (relation extraction)
    linking: list[list[int]] = field(default_factory=list)


@dataclass
class Doc:
    name: str
    image_path: Path
    width: int
    height: int
    entities: list[Entity]


@dataclass
class EncodedDoc:
    name: str
    pixels: np.ndarray  # uint8 [3,224,224]
    ids: np.ndarray  # [N] content pieces
    boxes: np.ndarray  # [N,4]
    token_labels: np.ndarray  # [N] label id or -100
    word_gold: list[str]
    word_token: np.ndarray  # [W] token index carrying the word's prediction
    word_direct: np.ndarray  # [W] bool, token starts inside the word
    windows: list[tuple[int, int]] = field(default_factory=list)
    ent_first: dict[int, int] = field(default_factory=dict)  # entity id -> its first piece (entities with pieces only)


def _entities(raw: list[dict]) -> list[Entity]:
    return [Entity(e["label"].lower(), e["box"], [(w["text"], w["box"]) for w in e["words"]], e.get("id", -1), e.get("linking", []))
            for e in raw]


def load_docs(dataset: str, split: str, root: Path | None = None) -> list[Doc]:
    """FUNSD: ``{training,testing}_data/{annotations/*.json,images/*.png}``; XFUND-ja: ``ja.{train,val}.json`` (val = test)."""
    docs: list[Doc] = []
    if dataset == "funsd":
        base = (root or FUNSD_DIR) / {"train": "training_data", "test": "testing_data"}[split]
        for ann in sorted((base / "annotations").glob("*.json")):
            img = base / "images" / f"{ann.stem}.png"
            with Image.open(img) as im:
                w, h = im.size
            docs.append(Doc(ann.stem, img, w, h, _entities(json.loads(ann.read_text())["form"])))
    elif dataset == "xfund_ja":
        base = root or XFUND_DIR
        js = json.loads((base / f"ja.{ {'train': 'train', 'test': 'val'}[split] }.json").read_text())
        for d in js["documents"]:
            docs.append(Doc(d["id"], base / "images" / d["img"]["fname"], d["img"]["width"], d["img"]["height"], _entities(d["document"])))
    else:
        raise ValueError(dataset)
    return docs


def load_pixels(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
        return np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1))


def norm_box(box: list[int], width: int, height: int) -> list[int]:
    x0, y0, x1, y1 = box
    out = [round(1000 * x0 / width), round(1000 * y0 / height), round(1000 * x1 / width), round(1000 * y1 / height)]
    return [min(1000, max(0, v)) for v in out]


def make_windows(n: int, max_content: int = MAX_CONTENT, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """Sliding windows over ``n`` pieces; a single window if it fits."""
    if n <= max_content:
        return [(0, n)]
    step, out, s = max_content - overlap, [], 0
    while True:
        out.append((s, min(s + max_content, n)))
        if s + max_content >= n:
            return out
        s += step


def _word_spans(texts: list[str], joiner: str) -> tuple[str, list[tuple[int, int]]]:
    spans, pos = [], 0
    for i, t in enumerate(texts):
        pos += len(joiner) if i else 0
        spans.append((pos, pos + len(t)))
        pos += len(t)
    return joiner.join(texts), spans


def encode_doc(doc: Doc, tok, joiner: str) -> EncodedDoc | None:
    """Tokenize the entities of a page; see the module docstring for the labeling rules."""
    ents = []
    for e in doc.entities:
        words = [(t.strip(), b) for t, b in e.words if t.strip()]
        if words:
            ents.append((e, words))
    if not ents:
        return None
    texts, spans = zip(*(_word_spans([t for t, _ in w], joiner) for _, w in ents))
    enc = tok(list(texts), add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=False)
    ids, boxes, labels, w_gold, w_tok, w_direct, ent_first = [], [], [], [], [], [], {}
    for (e, words), text, wspans, tids, offs in zip(ents, texts, spans, enc["input_ids"], enc["offset_mapping"]):
        pieces = tok.convert_ids_to_tokens(tids)
        starts = []
        for (s, t), piece in zip(offs, pieces):  # first non-space character of the piece; empty pieces (e.g. a lone "▁") are not valid
            while s < t and text[s].isspace():
                s += 1
            starts.append(s if s < t and piece != "\u2581" else -1)  # XLM-R may give a lone "▁" the span of the next char
        valid = [i for i, s in enumerate(starts) if s >= 0]
        if not valid:
            continue
        vs = np.array([starts[i] for i in valid])
        base = len(ids)
        lab = np.full(len(tids), IGNORE, dtype=np.int8)
        box = norm_box(e.box, doc.width, doc.height)
        for j, (a, b) in enumerate(wspans):
            tag = "O" if e.label == "other" else ("B-" if j == 0 else "I-") + e.label.upper()
            k = int(np.searchsorted(vs, a))
            direct = k < len(vs) and vs[k] < b
            t_idx = valid[k] if direct else valid[max(k - 1, 0)]
            if direct:
                lab[t_idx] = L2I[tag]
            w_gold.append(tag), w_tok.append(base + t_idx), w_direct.append(direct)
        ent_first[e.id] = base
        ids += tids
        boxes += [box] * len(tids)
        labels += lab.tolist()
    n = len(ids)
    if n == 0:
        return None
    return EncodedDoc(doc.name, load_pixels(doc.image_path), np.array(ids, np.int32), np.array(boxes, np.int16).reshape(n, 4),
                      np.array(labels, np.int8), w_gold, np.array(w_tok), np.array(w_direct), make_windows(n), ent_first)


def window_arrays(d: EncodedDoc, span: tuple[int, int], bos: int, eos: int) -> dict:
    """Window with <s>/</s> (boxes [0,0,0,0], labels -100) -- identical special-token handling as in pretraining."""
    s, e = span
    n = e - s
    ids = np.concatenate([[bos], d.ids[s:e], [eos]]).astype(np.int64)
    boxes = np.zeros((n + 2, 4), np.int64)
    boxes[1:-1] = d.boxes[s:e]
    labels = np.concatenate([[IGNORE], d.token_labels[s:e], [IGNORE]]).astype(np.int64)
    return {"input_ids": ids, "bbox": boxes, "labels": labels, "pixels": d.pixels, "span": span}


def pad_batch(items: list[dict], pad_id: int) -> dict:
    import torch

    t = max(len(i["input_ids"]) for i in items)
    out = {"input_ids": np.full((len(items), t), pad_id, np.int64), "bbox": np.zeros((len(items), t, 4), np.int64),
           "labels": np.full((len(items), t), IGNORE, np.int64), "attention_mask": np.zeros((len(items), t), np.int64)}
    for k, it in enumerate(items):
        n = len(it["input_ids"])
        out["input_ids"][k, :n], out["bbox"][k, :n], out["labels"][k, :n], out["attention_mask"][k, :n] = (
            it["input_ids"], it["bbox"], it["labels"], 1)
    batch = {k: torch.from_numpy(v) for k, v in out.items()}
    batch["pixel_values"] = torch.from_numpy(np.stack([i["pixels"] for i in items]))  # uint8, normalized on the GPU
    return batch


def merge_window_predictions(n: int, parts: list[tuple[tuple[int, int], np.ndarray]]) -> np.ndarray:
    """Token predictions from overlapping windows: each token takes the window where it is farthest from the edge."""
    pred, best = np.zeros(n, np.int64), np.full(n, -1)
    for (s, e), p in parts:
        idx = np.arange(e - s)
        margin = np.minimum(idx, e - s - 1 - idx)
        better = margin > best[s:e]
        pred[s:e][better], best[s:e][better] = p[better], margin[better]
    return pred


def word_predictions(d: EncodedDoc, token_pred: np.ndarray) -> list[str]:
    """Token predictions -> one BIO tag per annotation word (rule in the module docstring)."""
    out = []
    for t, direct in zip(d.word_token, d.word_direct):
        tag = LABELS[int(token_pred[t])]
        out.append(tag if direct or tag == "O" else "I-" + tag[2:])
    return out


def truncation_stats(docs: list[EncodedDoc]) -> dict:
    n = np.array([len(d.ids) for d in docs])
    over = np.maximum(n - MAX_CONTENT, 0)
    return {"docs": len(docs), "pieces_p50": float(np.median(n)), "pieces_p90": float(np.percentile(n, 90)),
            "pieces_max": int(n.max()), "docs_over_510": int((n > MAX_CONTENT).sum()),
            "docs_over_510_frac": float((n > MAX_CONTENT).mean()), "pieces_lost_if_truncated_frac": float(over.sum() / n.sum()),
            "mean_windows_per_doc": float(np.mean([len(d.windows) for d in docs]))}
