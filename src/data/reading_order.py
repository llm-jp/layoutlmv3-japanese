"""Column-aware reading order for text lines (recursive XY-cut on line boxes).

Why: MuPDF `get_text(sort=True)` sorts *blocks* by (y, x), which interleaves the columns of multi-column pages block
by block (seen on NDL pages). Boxes are stored, so order can be fixed without re-rendering.

Algorithm (on 0..1000 boxes): project the boxes of a region onto x and y; whitespace gaps between the merged
intervals are candidate cuts. Cut at the widest gap (x-gaps = gutters are compared in absolute units with y-gaps);
an x-cut yields columns (left->right, or right->left on vertical-writing pages), a y-cut yields bands (top->bottom);
recurse. A region without gaps is a leaf, ordered by (y, x) — or by (-x, y) for vertical writing.
"""
from __future__ import annotations

MIN_X_GAP = 8       # gutter at least 0.8 % of the page width
MIN_Y_GAP = 3       # band gap at least 0.3 % of the page height


def is_vertical_page(lines: list[dict]) -> bool:
    """Most multi-character lines are tall and narrow (縦書き)."""
    votes = [(b[3] - b[1]) > 2 * (b[2] - b[0]) for ln in lines if len(ln["text"]) >= 3 for b in [ln["box"]]]
    return bool(votes) and sum(votes) > len(votes) / 2


def _gaps(intervals: list[tuple[int, int]], min_gap: int) -> list[tuple[int, int]]:
    """Whitespace gaps (start, end) between merged intervals, widest first not required."""
    out, end = [], None
    for a, b in sorted(intervals):
        if end is not None and a - end >= min_gap:
            out.append((end, a))
        end = b if end is None else max(end, b)
    return out


def _order(idx: list[int], boxes: list[list[int]], vertical: bool, depth: int = 0) -> list[int]:
    if len(idx) <= 1 or depth > 40:
        return _leaf(idx, boxes, vertical)
    xg = _gaps([(boxes[i][0], boxes[i][2]) for i in idx], MIN_X_GAP)
    yg = _gaps([(boxes[i][1], boxes[i][3]) for i in idx], MIN_Y_GAP)
    bx = max(xg, key=lambda g: g[1] - g[0], default=None)
    by = max(yg, key=lambda g: g[1] - g[0], default=None)
    if bx is None and by is None:
        return _leaf(idx, boxes, vertical)
    if by is None or (bx is not None and bx[1] - bx[0] >= by[1] - by[0]):
        cut = (bx[0] + bx[1]) / 2
        first = [i for i in idx if boxes[i][2] <= cut]
        second = [i for i in idx if boxes[i][2] > cut]
        if vertical:                      # vertical writing: columns run right to left
            first, second = second, first
    else:
        cut = (by[0] + by[1]) / 2
        first = [i for i in idx if boxes[i][3] <= cut]
        second = [i for i in idx if boxes[i][3] > cut]
    if not first or not second:           # degenerate cut (should not happen with merged intervals)
        return _leaf(idx, boxes, vertical)
    return _order(first, boxes, vertical, depth + 1) + _order(second, boxes, vertical, depth + 1)


def _leaf(idx: list[int], boxes: list[list[int]], vertical: bool) -> list[int]:
    if vertical:
        return sorted(idx, key=lambda i: (-boxes[i][2], boxes[i][1]))
    return sorted(idx, key=lambda i: (boxes[i][1], boxes[i][0]))


def reorder_lines(lines: list[dict]) -> list[dict]:
    """Return `lines` in column-aware reading order (new list; the line dicts are not modified)."""
    if len(lines) <= 1:
        return list(lines)
    boxes = [ln["box"] for ln in lines]
    return [lines[i] for i in _order(list(range(len(lines))), boxes, is_vertical_page(lines))]
