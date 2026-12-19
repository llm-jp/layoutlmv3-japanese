#!/bin/bash
# Evaluate one pretraining checkpoint: FUNSD / XFUND(ja) SER, or XFUND(ja) RE with TASK=re.
#   (1) HF export; (2) lr grid {1,2,3,5}e-5 on a 70/30 split of the training documents, 5 seeds;
#   (3) training on the full training set at the lr with the best mean validation F1, 5 seeds, test split.
#   bash scripts/lv3/eval_ckpt.sh 500000
#   -> runs/eval_step0500000/ft/{tune_*,test_*}.json (RE: re_tune_*, re_test_*).
#   TASK=re: relation extraction (finetune_re.py, XFUND(ja) only). DATASETS="xfund_ja" limits the SER datasets.
#   CKPT_DIR=<dir> TAG=<name> evaluates <dir>/step_N into runs/eval_<name>_stepN (other pretraining runs).
#   Uses every visible GPU: the tasks of each stage go round-robin over the GPUs.
set -uo pipefail
STEP=$(printf %07d "${1:?step}")
CKPT=${CKPT_DIR:-runs/lv3-ja-pretrain-500k/checkpoints}/step_$STEP
[ -f "$CKPT/COMPLETE" ] || { echo "eval_ckpt: $CKPT has no COMPLETE marker, not evaluating"; exit 1; }
OUT=$RUN_ROOT/eval_${TAG:+${TAG}_}step$STEP MODEL=$OUT/export
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?}"; NGPU=${#GPUS[@]}
mkdir -p "$OUT/ft"
TASK=${TASK:-ser}; FT=scripts/lv3/finetune_$TASK.py; P=$([ "$TASK" = ser ] || echo "${TASK}_")
if [ "$TASK" = re ]; then DATASETS=xfund_ja; fi
[ -f "$OUT/export/config.json" ] || python scripts/lv3/export_hf.py --ckpt "$CKPT" --out "$OUT/export" > "$OUT/export.log" 2>&1 || exit 1
# run_stage "<task>" ...: task i runs on the job's GPU number i % NGPU; the tasks of one GPU run one after another
run_stage() {
  local g pids=() rc=0
  for ((g = 0; g < NGPU; g++)); do
    ( set -e; for ((i = g; i < $#; i += NGPU)); do a=("$@"); CUDA_VISIBLE_DEVICES=${GPUS[g]} bash -c "${a[i]}"; done ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}
tasks=()
for ds in ${DATASETS:-funsd xfund_ja}; do
  for lr in 1e-5 2e-5 3e-5 5e-5; do
    [ -f "$OUT/ft/${P}tune_${ds}_lr$lr.json" ] && continue
    tasks+=("python $FT --model_dir '$MODEL' --dataset $ds --lrs $lr --tune_seeds 5 --tune_only \
      --out '$OUT/ft/${P}tune_${ds}_lr$lr.json' > '$OUT/ft/${P}tune_${ds}_lr$lr.log' 2>&1")
  done
done
status=0
[ ${#tasks[@]} = 0 ] || run_stage "${tasks[@]}" || exit 1
tasks=()
for ds in ${DATASETS:-funsd xfund_ja}; do
  best=$(python - "$OUT/ft" "${P}tune_$ds" <<'PY'
import json, sys
from pathlib import Path
runs = [json.loads(p.read_text()) for p in Path(sys.argv[1]).glob(f"{sys.argv[2]}_lr*.json")]
rows = [t for r in runs for t in r["tuning"]]
print(max(rows, key=lambda t: (t["val_f1_mean"], -t["lr"]))["lr"])
PY
)
  tasks+=("python $FT --model_dir '$MODEL' --dataset $ds --lr $best --seeds 5 \
    --out '$OUT/ft/${P}test_$ds.json' > '$OUT/ft/${P}test_$ds.log' 2>&1")
done
run_stage "${tasks[@]}" || status=1
exit $status
