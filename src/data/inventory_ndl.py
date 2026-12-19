"""Inventory of the local NDL WARP PDF mirror (stdlib only).

Walks $NDL_PDF_ROOT/{tree}/{leaf}/*.pdf with a process pool and writes one
TSV line per PDF: relative path, size in bytes. Writes a summary JSON with
counts per tree. Page counts are taken later, in the build step.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def scan_leaf(leaf: str) -> list[tuple[str, int]]:
    out = []
    with os.scandir(leaf) as it:
        for e in it:
            if e.name.endswith(".pdf") and e.is_file(follow_symlinks=False):
                out.append((e.path, e.stat(follow_symlinks=False).st_size))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("NDL_PDF_ROOT"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    root = Path(a.root)
    leaves = sorted(str(p) for t in sorted(root.iterdir()) if t.is_dir()
                    for p in sorted(t.iterdir()) if p.is_dir())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_tree: dict[str, list[int]] = {}
    with open(out / "pdfs.tsv.tmp", "w") as f, ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(scan_leaf, leaves, chunksize=8):
            for path, size in rows:
                rel = os.path.relpath(path, root)
                f.write(f"{rel}\t{size}\n")
                c = per_tree.setdefault(rel.split("/", 1)[0], [0, 0])
                c[0] += 1
                c[1] += size
    os.replace(out / "pdfs.tsv.tmp", out / "pdfs.tsv")
    summary = {
        "root": str(root), "leaves": len(leaves),
        "pdfs": sum(c[0] for c in per_tree.values()),
        "bytes": sum(c[1] for c in per_tree.values()),
        "per_tree": {k: {"pdfs": v[0], "bytes": v[1]} for k, v in sorted(per_tree.items())},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("leaves", "pdfs", "bytes")}))


if __name__ == "__main__":
    main()
