#!/bin/bash
# Page corpus (CPU only; needs $NDL_PDF_ROOT and the pdfa tars from scripts/download_assets.sh).
# NDL: list the PDFs under $NDL_PDF_ROOT once, plan once (seeded PDF sample, duplicate PDFs removed, split by PDF),
# then val / vqval / train shards in NPROC parallel builders of WORKERS processes each; the first VQKD_SHARDS train
# shards also get 448 px copies (VQ-KD train).
# pdfa: local tar 0 = val (+448 px, VQ-KD val), tars 1-16 = train + 448 px (VQ-KD train), the rest = train only.
# Rerunning resumes (finished shards have .done); merge_report.py runs at the end. Logs: $RUN_DIR (runs/build_all).
#   bash scripts/data/build_all.sh
set -uo pipefail
RUN_DIR=${RUN_DIR:-$RUN_ROOT/build_all}
mkdir -p "$RUN_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NPROC=${NPROC:-5}; WORKERS=${WORKERS:-15}; VQKD_SHARDS=${VQKD_SHARDS:-116}; NTRAIN=2100
P="--train-pages 21000000 --val-pages 20000 --vqkd-val-pages 50000 --pdfs-per-shard 2500"
B="python scripts/data/build_ndl_corpus.py $P --workers $WORKERS"
F="sed -u /onnxruntime/d"
pids=()
wait_all() {  # every builder of a phase must succeed
  local p; for p in "${pids[@]}"; do wait "$p" || { echo "FAILED: builder pid $p" >&2; exit 1; }; done; pids=()
}
[ -f data/inventory/ndl_mirror/pdfs.tsv ] || python src/data/inventory_ndl.py --out data/inventory/ndl_mirror || exit 1
[ -f data/corpus/ndl_plan.json ] || python scripts/data/build_ndl_corpus.py --plan-only $P 2>&1 | $F
$B --split val --shards 0:2 2>&1 | $F > "$RUN_DIR/ndl_val.log" & pids+=($!)
$B --split vqval --shards 0:5 2>&1 | $F > "$RUN_DIR/ndl_vqval.log" & pids+=($!)
python scripts/data/build_pdfa_corpus.py --tars local0:1 --split val --vqkd448 --workers $WORKERS 2>&1 | $F > "$RUN_DIR/pdfa_val.log" & pids+=($!)
wait_all
python scripts/data/build_pdfa_corpus.py --tars local1:17 --split train --vqkd448 --workers $WORKERS 2>&1 | $F > "$RUN_DIR/pdfa_vq.log" & pids+=($!)
python scripts/data/build_pdfa_corpus.py --tars local17: --split train --workers $WORKERS 2>&1 | $F > "$RUN_DIR/pdfa_rest.log" & pids+=($!)
vstep=$(( (VQKD_SHARDS + 3) / 4 ))
for p in 0 1 2 3; do
  a=$((p*vstep)); b=$((a+vstep)); [ $b -gt $VQKD_SHARDS ] && b=$VQKD_SHARDS
  $B --split train --shards $a:$b --vqkd448 2>&1 | $F > "$RUN_DIR/ndl_train_vq_$p.log" & pids+=($!)
done
wait_all
step=$(( (NTRAIN - VQKD_SHARDS + NPROC - 1) / NPROC ))
for p in $(seq 0 $((NPROC-1))); do
  a=$((VQKD_SHARDS + p*step)); b=$((a+step)); [ $b -gt $NTRAIN ] && b=$NTRAIN
  $B --split train --shards $a:$b 2>&1 | $F > "$RUN_DIR/ndl_train_$p.log" & pids+=($!)
done
wait_all
python scripts/data/merge_report.py 2>&1 | $F
