#!/bin/bash
set -euo pipefail
cd "$HOME/Documents/Projects/DCR"
export PYTHONPATH="$PWD:$PWD/data2vec_main:$PWD/scripts"
PY=python
EMB=data/processed/full_chart_baseline_a20d_h4c_v2
VAL=/tmp/val_unseen_ids.txt
while [ ! -f "$EMB/emb_train.npz" ]; do sleep 10; done
echo "[a20d-probe] start $(date +%F' '%T)"
for pool in judgement mean; do
  for mode in gaussian bt; do
    P=$EMB/probe/$pool-$mode
    echo "[a20d-probe] full pool=$pool mode=$mode"
    $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$P"       --head mean --pool "$pool" --mode "$mode"       --max-pairs 2000000 --lam-grid 1e-4,1e-3 --maxiter 100
    LAM=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['lam'])" "$P/metrics.json")
    echo "[a20d-probe] clean pool=$pool mode=$mode lam=$LAM"
    $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$P-cv"       --head mean --pool "$pool" --mode "$mode" --lam-grid "$LAM"       --max-pairs 2000000 --maxiter 100 --val-ids "$VAL"
  done
done
echo "[a20d-probe] DONE $(date +%F' '%T)"
