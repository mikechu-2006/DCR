#!/usr/bin/env bash
# 4-readout schedule x checkpoint experiment (L128 ep05, readout heads only).
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/e3_e4/headvar
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
mkdir -p "$R/logs" "$R/steps"
COMMON="--emb-root $R/emb --radii l128 --epochs ep05 --arms A,B --split-table data/processed/step1_h4c_fixed180_a995_split.parquet --threads 8 --device cuda --max-pairs 2000000 --seeds 0,1,2,3,4,5,6,7 --epochs-readout 10 --patience 99 --dump-final-epoch 1"
run_step() {
  local name="$1"; shift
  if [ -f "$R/steps/$name.done" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name $(date +%F' '%T)"
  "$P" "$@" > "$R/logs/$name.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[fail] $name rc=$rc"; tail -25 "$R/logs/$name.log"; exit $rc; fi
  date +%F' '%T > "$R/steps/$name.done"
  echo "[done] $name $(date +%F' '%T)"
}
run_step sched_10ep scripts/fit_radius_readout_matrix.py $COMMON --sched-epochs 10 --out-dir "$R/sched_10ep"
run_step sched_40ep scripts/fit_radius_readout_matrix.py $COMMON --sched-epochs 40 --out-dir "$R/sched_40ep"
echo "SCHED_CKPT_DONE $(date +%F' '%T)"
