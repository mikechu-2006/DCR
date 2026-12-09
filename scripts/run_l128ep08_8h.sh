#!/usr/bin/env bash
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/e3_e4/headvar
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
mkdir -p "$R/logs" "$R/steps"
if [ -f "$R/steps/matrix_l128ep08_8h.done" ]; then echo "[skip]"; exit 0; fi
"$P" scripts/fit_radius_readout_matrix.py --emb-root "$R/emb" --radii l128 --epochs ep08 --arms A,B \
  --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
  --threads 8 --device cuda --max-pairs 2000000 --seeds 0,1,2,3,4,5,6,7 \
  --out-dir "$R/matrix_l128ep08_8h" > "$R/logs/matrix_l128ep08_8h.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "[fail] rc=$rc"; tail -20 "$R/logs/matrix_l128ep08_8h.log"; exit $rc; fi
date +%F' '%T > "$R/steps/matrix_l128ep08_8h.done"
echo "L128_EP08_8H_DONE $(date +%F' '%T)"
