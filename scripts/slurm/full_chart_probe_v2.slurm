#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J fcprobe2
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/full_chart_probe2_%A_%a.out
#SBATCH -e logs/full_chart_probe2_%A_%a.err
#SBATCH --array=0-4
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python
case "$SLURM_ARRAY_TASK_ID" in
  0) ARM=d256 ;;
  1) ARM=s256g ;;
  2) ARM=s256l ;;
  3) ARM=s512g ;;
  4) ARM=s512l ;;
  *) echo "bad array id"; exit 2 ;;
esac
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
OUT=$ROOT/$ARM/s0/post_v2
EMB=$OUT/emb
export EMB
VAL_IDS=data/processed/full_chart_val_unseen_ids.txt
mkdir -p "$OUT/probe" logs
echo "[fcprobe2] host=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID arm=$ARM start=$(date +%F' '%T)"
echo "[fcprobe2] ETA: 8 probes x 2M pairs, expected 10-25 min"
HAS_ZG=$($PY - <<'PY'
import numpy as np, os
z = np.load(os.environ["EMB"] + "/emb_test.npz")
print("1" if "zg" in z.files else "0")
PY
)
COMMON="--emb-dir $EMB --max-pairs 2000000 --maxiter 100"
for pool in judgement mean; do
  for mode in gaussian bt; do
    P=$OUT/probe/$pool-$mode
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid 1e-4,1e-3       --out-dir "$P" --head mean --pool "$pool" --mode "$mode"
    LAM=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['lam'])" "$P/metrics.json")
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid "$LAM"       --out-dir "$P-cv" --head mean --pool "$pool" --mode "$mode" --val-ids "$VAL_IDS"
  done
done
if [ "$HAS_ZG" = "1" ]; then
  for mode in gaussian bt; do
    P=$OUT/probe/global-$mode
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid 1e-4,1e-3       --out-dir "$P" --head global --mode "$mode"
    LAM=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['lam'])" "$P/metrics.json")
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid "$LAM"       --out-dir "$P-cv" --head global --mode "$mode" --val-ids "$VAL_IDS"
  done
fi
echo "[fcprobe2] DONE arm=$ARM $(date +%F' '%T)"
