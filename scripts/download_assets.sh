#!/bin/bash
# Download the public inputs of the pipeline (needs internet; idempotent, so a failed run can simply be repeated):
#   models   FacebookAI/xlm-roberta-base (text initialization, vocabulary), microsoft/dit-large (VQ-KD teacher)
#   beitv2   the public BEiT v2 VQ-KD tokenizer (image tokenizer comparison only; not used by the released model)
#   eval     FUNSD and XFUND(ja) -> data/eval/{funsd,xfund_ja}
#   pdfa     120 of the 1,800 pixparse/pdfa-eng-wds shards (random sample, seed 199; ~99 GB) -> data/raw/pdfa
# NDL WARP PDFs cannot be downloaded by this script: see README.md "Data".
#   bash scripts/download_assets.sh [models] [beitv2] [eval] [pdfa]     (default: all)
set -euo pipefail
source scripts/env.sh
export HF_HUB_OFFLINE=0
STEPS=${*:-models beitv2 eval pdfa}
has() { [[ " $STEPS " == *" $1 "* ]]; }

fetch() {  # fetch URL FILE: download to FILE.part, then rename (a partial file is never mistaken for a finished one)
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

if has models; then
  python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["FacebookAI/xlm-roberta-base", "microsoft/dit-large"]:
    print(repo, snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt"]))
PY
fi

if has beitv2; then  # URL from the microsoft/unilm beit2 README
  fetch https://github.com/addf400/files/releases/download/BEiT-v2/vqkd_encoder_base_decoder_3x768x12_clip-d5036aa7.pth \
    "$DATA_ROOT/external/beitv2/vqkd_encoder_base_decoder_3x768x12_clip-d5036aa7.pth"
fi

if has eval; then
  E=$DATA_ROOT/eval
  if [ ! -d "$E/funsd/testing_data" ]; then  # https://guillaumejaume.github.io/FUNSD/ (non-commercial research use)
    fetch https://guillaumejaume.github.io/FUNSD/dataset.zip "$E/raw/funsd.zip"
    rm -rf "$E/raw/funsd" && python -m zipfile -e "$E/raw/funsd.zip" "$E/raw/funsd"
    mkdir -p "$E/funsd" && mv "$E/raw/funsd/dataset/training_data" "$E/raw/funsd/dataset/testing_data" "$E/funsd/"
  fi
  X=$E/xfund_ja  # https://github.com/doc-analysis/XFUND (CC BY-NC-SA 4.0); the "val" split is the test set
  for s in train val; do
    fetch "https://github.com/doc-analysis/XFUND/releases/download/v1.0/ja.$s.json" "$X/ja.$s.json"
    fetch "https://github.com/doc-analysis/XFUND/releases/download/v1.0/ja.$s.zip" "$X/ja.$s.zip"
    python - "$X/ja.$s.zip" "$X/images" <<'PY'
import sys, zipfile
from pathlib import Path
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(sys.argv[1]) as z:  # flatten: images/<file name>
    for m in z.infolist():
        if not m.is_dir() and not (out / Path(m.filename).name).exists():
            (out / Path(m.filename).name).write_bytes(z.read(m))
PY
  done
  python - "$E" <<'PY'
import json, sys
from pathlib import Path
e = Path(sys.argv[1])
for s in ("train", "val"):
    docs = json.loads((e / f"xfund_ja/ja.{s}.json").read_text())["documents"]
    missing = [d["img"]["fname"] for d in docs if not (e / "xfund_ja/images" / d["img"]["fname"]).exists()]
    print(f"XFUND ja.{s}: {len(docs)} documents, {len(missing)} images missing")
    assert not missing, missing[:5]
for s in ("training_data", "testing_data"):
    print(f"FUNSD {s}: {len(list((e / 'funsd' / s / 'annotations').glob('*.json')))} documents")
PY
fi

if has pdfa; then
  python - <<'PY'
import os, random
from huggingface_hub import hf_hub_download
random.seed(199)
shards = sorted(random.sample(range(1800), 120))
for i in shards:
    hf_hub_download("pixparse/pdfa-eng-wds", f"pdfa-eng-train-{i:04d}.tar", repo_type="dataset",
                    local_dir=os.path.join(os.environ["DATA_ROOT"], "raw/pdfa"))
print("pdfa shards", shards)
PY
fi
