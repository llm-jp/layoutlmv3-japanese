#!/bin/bash
# Source once per shell before running any step: repository-local data / run / cache directories and PYTHONPATH.
set -euo pipefail

export WORK_ROOT=${WORK_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}

# ---- runtime directories (git-ignored)
export DATA_ROOT=$WORK_ROOT/data
export RUN_ROOT=$WORK_ROOT/runs
export CACHE_ROOT=$WORK_ROOT/cache
export VENV=$WORK_ROOT/envs/main
mkdir -p "$DATA_ROOT" "$RUN_ROOT" "$CACHE_ROOT"

# ---- NDL WARP PDFs (read-only input): {tree}/{leaf}/NNNNNNNNN.pdf; see README.md "Data"
export NDL_PDF_ROOT=${NDL_PDF_ROOT:-}

# ---- caches
export HF_HOME=${HF_HOME:-$CACHE_ROOT/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}     # download steps set HF_HUB_OFFLINE=0
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/torchinductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$WORK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
