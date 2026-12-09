#!/usr/bin/env bash
# Head-mode diagnostic: from the same L512 ep08, train only blocks 5-8 + output
# LayerNorm at enc LR 2e-6 for 50 steps, with either the frozen s00 head or the
# frozen 10-head ensemble as the training readout.  Both arms are evaluated with
# the same frozen 10-head ensemble.
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
BASE=results/l512_b_finetune_20261208
STEPS=50
MILES=0,50
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
export TMPDIR=/tmp/dcr_tmp
export TORCHINDUCTOR_CACHE_DIR=/tmp/dcr_tmp/inductor
export TRITON_CACHE_DIR=/tmp/dcr_tmp/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p /tmp/dcr_tmp
arm() {  # $1 head-mode, $2 out dir
  echo "[diag] $(date '+%F %T') head-mode=$1 -> $2" | tee -a /tmp/dcr_tmp/diag.log
  mkdir -p "$2"
  set -o pipefail
  "$P" scripts/finetune_l512_bt.py train --steps "$STEPS" --milestones "$MILES" \
      --workers 2 --out "$2" --head-mode "$1" --skip-head-only \
      --enc-lr 2e-6 --mb-tokens 65536 --batch-pairs 64 --pair-seed 0 \
      2>&1 | tee -a "$2/train.log"
  return $?
}
arm frozen_single "$BASE/lr2e6_s00" || exit 1
arm frozen_ens10 "$BASE/lr2e6_ens10" || exit 1
echo "[diag] $(date '+%F %T') training done; ensemble test scoring" | tee -a /tmp/dcr_tmp/diag.log
for d in lr2e6_s00 lr2e6_ens10; do
  "$P" scripts/score_ens_l512.py --out "$BASE/$d" --steps 0,$STEPS 2>&1 | tail -4
done
echo "[diag] $(date '+%F %T') DONE" | tee -a /tmp/dcr_tmp/diag.log
