#!/usr/bin/env bash
# O5: aligned soft pair labels - same 256-pair stream as C, but the BT label is
# replaced by sigmoid((T_b - T_a)/tau) from the chart-level oracle difficulty.
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
BASE=results/l512_b_finetune_20261208
OUT=$BASE/o5_soft_2e6_p256_s50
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
attempt=0
while [ "$attempt" -lt 5 ]; do
  attempt=$((attempt + 1))
  echo "[o5] attempt $attempt $(date '+%F %T')" | tee -a "$OUT/train.log"
  set -o pipefail
  "$P" scripts/finetune_l512_bt.py train --objective pair_soft --soft-tau 1.0 \
      --batch-pairs 256 --steps 50 --milestones 0,50 --save-every 10 --workers 2 \
      --out "$OUT" --head-mode frozen_ens10 --skip-head-only --enc-lr 2e-6 \
      --mb-tokens 65536 --pair-seed 0 --resume 2>&1 | tee -a "$OUT/train.log"
  rc=$?
  if [ -f "$OUT/step_000050/top4_ft/scores_val.parquet" ]; then
    echo "[o5] training complete (attempt $attempt)" | tee -a "$OUT/train.log"
    break
  fi
  echo "[o5] attempt $attempt rc=$rc without milestone 50; resuming" | tee -a "$OUT/train.log"
  sleep 10
done
if [ ! -f "$OUT/step_000050/top4_ft/scores_val.parquet" ]; then
  echo "[o5] FAILED after retries" | tee -a "$OUT/train.log"
  exit 1
fi
"$P" scripts/score_ens_l512.py --out "$OUT" --steps 0,50 --workers 2 2>&1 | tail -3
"$P" scripts/paired_bootstrap_scores.py --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
    --score "head_only=$HD/B/ensemble/scores_val.parquet,$HD/B/ensemble/scores_test.parquet" \
    --score "top4_ft=$OUT/ens/step_000050/scores_val.parquet,$OUT/ens/step_000050/scores_test.parquet" \
    --ref head_only --reps 2000 --out "$OUT/paired_ens50.json" > /dev/null 2>&1 || true
echo "[o5] $(date '+%F %T') DONE" | tee -a "$OUT/train.log"
