#!/usr/bin/env bash
# Effective-batch diagnostic: 2e-6 encoder LR, 256 pairs per update, 50 steps,
# frozen 10-head training readout, evaluated with the same frozen 10 heads.
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
BASE=results/l512_b_finetune_20261208
OUT=$BASE/b256_2e6_ens10
HD=results/e3_e4/headvar/tenseed_sched10_l512ep08/l512/ep08
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
export TMPDIR=/tmp/dcr_tmp
export TORCHINDUCTOR_CACHE_DIR=/tmp/dcr_tmp/inductor
export TRITON_CACHE_DIR=/tmp/dcr_tmp/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p /tmp/dcr_tmp "$OUT"
echo "[batch] $(date '+%F %T') train 256 pairs" | tee -a /tmp/dcr_tmp/batch.log
set -o pipefail
"$P" scripts/finetune_l512_bt.py train --steps 50 --milestones 0,50 --workers 2 \
    --out "$OUT" --head-mode frozen_ens10 --skip-head-only --enc-lr 2e-6 \
    --batch-pairs 256 --mb-tokens 65536 --pair-seed 0 2>&1 | tee -a "$OUT/train.log" || exit 1
echo "[batch] $(date '+%F %T') ens scoring" | tee -a /tmp/dcr_tmp/batch.log
"$P" scripts/score_ens_l512.py --out "$OUT" --steps 0,50 --workers 2 2>&1 | tee -a "$OUT/train.log" | tail -3
"$P" scripts/paired_bootstrap_scores.py --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
    --score "head_only=$HD/B/ensemble/scores_val.parquet,$HD/B/ensemble/scores_test.parquet" \
    --score "top4_ft=$OUT/ens/step_000050/scores_val.parquet,$OUT/ens/step_000050/scores_test.parquet" \
    --ref head_only --reps 2000 --out "$OUT/paired_ens50.json" > /dev/null 2>&1 || true
echo "[batch] $(date '+%F %T') DONE" | tee -a /tmp/dcr_tmp/batch.log
