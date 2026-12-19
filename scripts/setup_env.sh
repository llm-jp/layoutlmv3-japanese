#!/bin/bash
# Build the main venv (envs/main). Tested versions: Python 3.12, torch 2.13.0+cu130, transformers 5.16.1.
set -euo pipefail
source scripts/env.sh
export HF_HUB_OFFLINE=0

uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
uv pip install --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.13.0 torchvision==0.28.0
uv pip install \
    transformers==5.16.1 timm safetensors sentencepiece tokenizers huggingface_hub \
    webdataset pymupdf pillow numpy scipy pyyaml tqdm seqeval datasets \
    scikit-learn pandas matplotlib einops
uv pip freeze > "$WORK_ROOT/envs/requirements.lock"

python - <<'PY'
import torch, transformers, timm, fitz, webdataset
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
print("transformers", transformers.__version__, "timm", timm.__version__, "pymupdf", fitz.VersionBind)
PY
