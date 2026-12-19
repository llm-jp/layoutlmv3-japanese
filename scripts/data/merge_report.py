"""Aggregate idx.tsv + stats.json of finished shards (and the global text-hash dedup pass) -> JSON.

Only shards with a .done marker are counted.  idx columns: key, n_lines, n_chars,
text_source[, sha1].  The duplicate rate is across ALL shards of a split (the
builder only dedups inside one shard).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard-dir", default="data/corpus/shards")
    ap.add_argument("--out", default="data/corpus/corpus_stats.json")
    a = ap.parse_args()
    root = Path(a.shard_dir)

    pages: Counter = Counter()
    chars: Counter = Counter()
    lines: Counter = Counter()
    dropped: Counter = Counter()
    shards: Counter = Counter()
    seen: dict[str, set[int]] = defaultdict(set)
    dup: Counter = Counter()
    for done in sorted(root.glob("*.done")):
        stem = done.name[:-len(".done")]
        split = stem.rsplit("-", 1)[0]
        shards[split] += 1
        for row in (root / f"{stem}.idx.tsv").read_text(encoding="utf-8").splitlines():
            f = row.split("\t")
            src = f[0].split("_", 1)[0]
            k = f"{split}/{src}/{f[3]}"
            pages[k] += 1
            lines[k] += int(f[1])
            chars[k] += int(f[2])
            if len(f) > 4 and f[4] not in ("", "-"):
                h = int(f[4][:16], 16)
                if h in seen[split]:
                    dup[split] += 1
                seen[split].add(h)
        sp = root / f"{stem}.stats.json"
        if sp.exists():
            st = json.loads(sp.read_text())
            for name, v in st.items():
                if name.startswith(("drop_", "pdf_error", "page_errors", "pdf_truncated")):
                    dropped[f"{split}/{name}"] += v
    per_split = Counter()
    for k, v in pages.items():
        per_split[k.split("/")[0]] += v
    report = {
        "shards": dict(shards), "pages": dict(pages), "pages_per_split": dict(per_split),
        "lines": dict(lines), "chars": dict(chars), "dropped": dict(dropped),
        "global_duplicate_pages": dict(dup),
        "global_duplicate_rate": {s: dup[s] / per_split[s] for s in per_split if per_split[s]},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({"pages_per_split": report["pages_per_split"], "dup_rate": report["global_duplicate_rate"]}))


if __name__ == "__main__":
    main()
