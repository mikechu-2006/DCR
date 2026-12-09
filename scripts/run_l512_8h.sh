#!/usr/bin/env bash
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/e3_e4/headvar
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
mkdir -p "$R/logs" "$R/steps"
run_step() {
  local name="$1"; shift
  if [ -f "$R/steps/$name.done" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name $(date +%F' '%T)"
  "$P" "$@" > "$R/logs/$name.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[fail] $name rc=$rc"; tail -20 "$R/logs/$name.log"; exit $rc; fi
  date +%F' '%T > "$R/steps/$name.done"
  echo "[done] $name $(date +%F' '%T)"
}
run_step matrix_l512ep05_8h scripts/fit_radius_readout_matrix.py --emb-root "$R/emb" --radii l512 --epochs ep05 --arms A,B --split-table data/processed/step1_h4c_fixed180_a995_split.parquet --threads 8 --device cuda --max-pairs 2000000 --seeds 0,1,2,3,4,5,6,7 --out-dir "$R/matrix_l512ep05_8h"
run_step matrix_l512ep08_8h scripts/fit_radius_readout_matrix.py --emb-root results/e3_e4/emb --radii l512 --epochs ep08 --arms A,B --split-table data/processed/step1_h4c_fixed180_a995_split.parquet --threads 8 --device cuda --max-pairs 2000000 --seeds 0,1,2,3,4,5,6,7 --out-dir "$R/matrix_l512ep08_8h"
echo "L512_8H_DONE $(date +%F' '%T)"
