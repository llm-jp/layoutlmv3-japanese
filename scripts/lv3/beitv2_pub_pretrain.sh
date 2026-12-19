#!/bin/bash
# Image tokenizer comparison: pretraining with the MIM targets of the PUBLIC BEiT v2 VQ-KD tokenizer (natural images, CLIP teacher),
# 500k config and schedule stopped at 100k (compare with step 100k of the main run, layer-16 tokenizer).
# Codes: data/corpus/codes/vqkd_beitv2_pub (scripts/vqkd/encode_corpus.py). Rerunning resumes.
#   bash scripts/lv3/beitv2_pub_pretrain.sh
set -euo pipefail
OUT=$RUN_ROOT/lv3-ja-pretrain-beitv2-pub
mkdir -p "$OUT"
exec bash scripts/lv3/launch_pretrain.sh --set run.name=lv3-ja-pretrain-beitv2-pub --set run.run_dir=$OUT \
  --set ckpt.dir=$OUT/checkpoints --set data.codes_dir=data/corpus/codes/vqkd_beitv2_pub \
  --set train.stop_step=100000 --set train.min_entropy_bits=5.0  # the public tokenizer's codes have only ~7.5 bits
