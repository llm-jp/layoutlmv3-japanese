"""XFUND(ja) relation extraction data, on top of ``ser_data``.

Task as in LayoutXLM (Xu et al. 2022): gold entities are given; every (question, answer) pair of a page
is a candidate; the model says whether it is a key-value link. Gold links come from the annotation ``linking`` field,
oriented question -> answer and de-duplicated (FUNSD lists each link on both entities); links between other label pairs
(header-question, ...) are not key-value relations and are dropped. Metric: micro F1 over the (question id, answer id)
pairs of all test pages; a gold link whose entity has no pieces counts as a miss.
"""
from __future__ import annotations

from .ser_data import Doc, EncodedDoc

ENT_TYPES = {"header": 0, "question": 1, "answer": 2, "other": 3}


def gold_relations(doc: Doc) -> set[tuple[int, int]]:
    label = {e.id: e.label for e in doc.entities}
    out = set()
    for e in doc.entities:
        for a, b in e.linking:
            la, lb = label.get(a), label.get(b)
            if (la, lb) == ("question", "answer"):
                out.add((a, b))
            elif (la, lb) == ("answer", "question"):
                out.add((b, a))
    return out


def candidates(doc: Doc, enc: EncodedDoc) -> list[tuple[int, int]]:
    """All (question id, answer id) pairs whose entities both have pieces, in annotation order."""
    q = [e.id for e in doc.entities if e.label == "question" and e.id in enc.ent_first]
    a = [e.id for e in doc.entities if e.label == "answer" and e.id in enc.ent_first]
    return [(h, t) for h in q for t in a]


def relation_prf(pred: list[set], gold: list[set]) -> dict:
    tp = sum(len(p & g) for p, g in zip(pred, gold))
    n_pred, n_gold = sum(map(len, pred)), sum(map(len, gold))
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"f1": 2 * p * r / (p + r) if p + r else 0.0, "precision": p, "recall": r, "n_pred": n_pred, "n_gold": n_gold, "tp": tp}
