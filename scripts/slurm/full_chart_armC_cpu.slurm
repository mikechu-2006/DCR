#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J fc_armC
#SBATCH -n 32
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o logs/full_chart_armC_%j.out
#SBATCH -e logs/full_chart_armC_%j.err
#
# Arm C: learned token weights on the frozen S512-L token cache.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
mkdir -p "$ROOT/s512l/s0/readout_arms/C" logs
echo "[fc_armC] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date +%F' '%T)"
echo "[fc_armC] ETA: L-BFGS over u(512) for 3 lambdas, expect 20-60 min on 32 CPU cores"
$PY scripts/fit_learned_token_weights.py \
  --token-dir "$ROOT/s512l/s0/token_states_v2" \
  --emb-dir "$ROOT/s512l/s0/post_v2/emb" \
  --a-run "$ROOT/s512l/s0/readout_arms/A" \
  --out-dir "$ROOT/s512l/s0/readout_arms/C" \
  --lam-grid 1e-4,1e-3,1e-2 --max-pairs 2000000 --maxiter 30 \
  --chunk-charts 96 --threads 32 \
  --val-ids data/processed/full_chart_val_unseen_ids.txt
echo "[fc_armC] DONE $(date +%F' '%T)"
