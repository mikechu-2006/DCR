#!/usr/bin/env bash
# Unified 10-MLP-seed readout at ep08: (B, BD3z) x (l128, l512),
# sched10 cosine (10-ep schedule), no early stop (patience 99), val-best epoch.
# Each step retries up to 3 times (shared host can kill long jobs).
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/e3_e4/headvar
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
mkdir -p "$R/logs" "$R/steps"
COMMON="--split-table data/processed/step1_h4c_fixed180_a995_split.parquet --threads 8 --device cuda --max-pairs 2000000 --arms B,BD3z --seeds 0,1,2,3,4,5,6,7,8,9 --epochs-readout 10 --patience 99 --sched-epochs 10"
run_step() {
  local name="$1"; shift
  if [ -f "$R/steps/$name.done" ]; then echo "[skip] $name"; return 0; fi
  local attempt rc
  for attempt in 1 2 3; do
    echo "[start] $name attempt=$attempt $(date +%F' '%T)"
    "$P" "$@" > "$R/logs/$name.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      date +%F' '%T > "$R/steps/$name.done"
      echo "[done] $name $(date +%F' '%T)"
      return 0
    fi
    echo "[retry] $name attempt=$attempt rc=$rc $(date +%F' '%T); tail:"
    tail -5 "$R/logs/$name.log"
    sleep 10
  done
  echo "[fail] $name rc=$rc"
  return 1
}
run_step tenseed_sched10_l128ep08 scripts/fit_radius_readout_matrix.py \
  --emb-root "$R/emb" --radii l128 --epochs ep08 $COMMON \
  --out-dir "$R/tenseed_sched10_l128ep08" || exit 1
run_step tenseed_sched10_l512ep08 scripts/fit_radius_readout_matrix.py \
  --emb-root results/e3_e4/emb --radii l512 --epochs ep08 $COMMON \
  --out-dir "$R/tenseed_sched10_l512ep08" || exit 1
echo "TEN_SEED_SCHED10_EP08_DONE $(date +%F' '%T)"
