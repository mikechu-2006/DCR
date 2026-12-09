#!/usr/bin/env bash
# Fixed-10-epoch, no early stop, but keep the 40-epoch cosine LR schedule:
# separates "early-stop selection noise" from "shorter LR schedule".
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/e3_e4/headvar
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
mkdir -p "$R/logs" "$R/steps"
OUT="$R/fixed_epoch10_lr40"
if [ -f "$R/steps/fixed_epoch10_lr40.done" ]; then echo "[skip] fixed_epoch10_lr40"; exit 0; fi
"$P" scripts/fit_radius_readout_matrix.py --emb-root "$R/emb" --radii l128 --epochs ep05 \
  --arms A,B --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
  --threads 8 --device cuda --max-pairs 2000000 --seeds 0,1,2,3,4,5,6,7 \
  --epochs-readout 10 --patience 99 --sched-epochs 40 --out-dir "$OUT" \
  > "$R/logs/fixed_epoch10_lr40.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "[fail] fixed_epoch10_lr40 rc=$rc"; tail -20 "$R/logs/fixed_epoch10_lr40.log"; exit $rc; fi
date +%F' '%T > "$R/steps/fixed_epoch10_lr40.done"
echo "FIXED_EPOCH_LR40_DONE $(date +%F' '%T)"
