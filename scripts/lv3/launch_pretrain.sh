#!/bin/bash
# Single-node torchrun launcher. Main run (500k steps, batch 2,048, 8x A100 40GB):
#   bash scripts/lv3/launch_pretrain.sh
# SIGUSR1 / SIGTERM to this script makes the training ranks write a checkpoint and exit; rerunning the same command
# resumes from the newest complete checkpoint.
set -uo pipefail
GPUS=${GPUS:-8}
python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" scripts/lv3/pretrain.py "$@" &
PID=$!
forward() {  # torchrun does not forward SIGUSR1: signal its direct children (the training ranks) ourselves
  for child in $(pgrep -P "$PID"); do kill -USR1 "$child" 2>/dev/null; done
}
trap forward USR1 TERM
while kill -0 "$PID" 2>/dev/null; do wait "$PID"; STATUS=$?; done
exit "${STATUS:-0}"
