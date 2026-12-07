#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J a20dprobe
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/a20d_probe_%j.out
#SBATCH -e logs/a20d_probe_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python
EMB=data/processed/full_chart_baseline_a20d_h4c_v2
VAL=data/processed/full_chart_val_unseen_ids.txt
echo "[a20dprobe] host=$(hostname) job=$SLURM_JOB_ID start=$(date +%F' '%T)"
echo "[a20dprobe] ETA: 8 probes x 2M pairs, expected 10-25 min"
for pool in judgement mean; do
  for mode in gaussian bt; do
    P=$EMB/probe/$pool-$mode
    $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$P"       --head mean --pool "$pool" --mode "$mode"       --max-pairs 2000000 --lam-grid 1e-4,1e-3 --maxiter 100
    LAM=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['lam'])" "$P/metrics.json")
    $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$P-cv"       --head mean --pool "$pool" --mode "$mode" --lam-grid "$LAM"       --max-pairs 2000000 --maxiter 100 --val-ids "$VAL"
  done
done
echo "[a20dprobe] DONE $(date +%F' '%T)"
