#!/bin/bash
# Image tokenizer comparison: pretraining with the MIM targets of the DiT-large FINAL-layer tokenizer, 500k config and schedule
# stopped at 100k (compare with step 100k of the main run, layer-16 tokenizer). Rerunning resumes.
#   bash scripts/lv3/final_teacher_pretrain.sh
set -euo pipefail
OUT=$RUN_ROOT/lv3-ja-pretrain-dit-final
mkdir -p "$OUT"
exec bash scripts/lv3/launch_pretrain.sh --set run.name=lv3-ja-pretrain-dit-final --set run.run_dir=$OUT \
  --set ckpt.dir=$OUT/checkpoints --set data.codes_dir=data/corpus/codes/vqkd_dit_final \
  --set train.stop_step=100000
