#!/bin/bash
# VQ-KD document-image tokenizer: DiT-large teacher, 1,281,167 pages x 100 epochs, batch 512,
# 5 warm-up epochs, re-initialization of rarely used codes (threshold 0.1). 8 GPUs.
#   bash scripts/vqkd/train_tokenizer.sh
# LAYER=16 (default, the released model's tokenizer) -> runs/vqkd_dit_l16; LAYER=final (DiT final layer = layer 24, image
# tokenizer comparison) -> runs/vqkd_dit_final. Rerunning the same command resumes from last.pt (saved every epoch).
set -euo pipefail
LAYER=${LAYER:-16}
if [ "$LAYER" = final ]; then OUT=$RUN_ROOT/vqkd_dit_final; LARG=; else OUT=$RUN_ROOT/vqkd_dit_l$LAYER; LARG="--teacher-layer $LAYER"; fi
mkdir -p "$OUT"
torchrun --standalone --nproc_per_node=${GPUS:-8} scripts/vqkd/train_vqkd.py --teacher dit $LARG --out-dir "$OUT" \
  --max-samples 1281167 --epochs 100 --warmup-epochs 5 --val-pages 50000 --workers 12 --seed 0 \
  --dead-threshold 0.1
