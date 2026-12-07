#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J fc_d1b2
#SBATCH -n 32
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/full_chart_d1b2_%j.out
#SBATCH -e logs/full_chart_d1b2_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
mkdir -p "$ROOT/s512l/s0/readout_arms/D1B2" logs
echo "[fc_d1b2] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date +%F' '%T)"
echo "[fc_d1b2] ETA: 10 chart folds + transfer checks, expect 10-25 min"
$PY scripts/fit_global_residual_oof2.py \
  --emb-dir "$ROOT/s512l/s0/post_v2/emb" \
  --arms-dir "$ROOT/s512l/s0/readout_arms" \
  --out-dir "$ROOT/s512l/s0/readout_arms/D1B2" \
  --folds 10 --lam-grid 1e-4,1e-3,1e-2 --max-pairs 2000000 --threads 32
echo "[fc_d1b2] DONE $(date +%F' '%T)"
