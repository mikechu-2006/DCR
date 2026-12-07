#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J fc_arms
#SBATCH -n 16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/full_chart_arms_%j.out
#SBATCH -e logs/full_chart_arms_%j.err
#
# Arms A (reproduction gate), B (MLP residual), D1 (global residual), D2 (joint)
# on the corrected-pooling S512-L embeddings.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
EMB=${EMB_DIR:-$ROOT/s512l/s0/post_v2/emb}
OUT=${OUT_DIR:-$ROOT/s512l/s0/readout_arms}
mkdir -p "$OUT" logs
echo "[fc_arms] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date +%F' '%T)"
echo "[fc_arms] emb=$EMB out=$OUT"
echo "[fc_arms] ETA: A reproduce + B x3 seeds + D1 + D2, expect 20-50 min on 16 CPU cores"
$PY scripts/fit_readout_arms.py --emb-dir "$EMB" --out-dir "$OUT" \
  --arms A,B,D1,D2 --lam-grid 1e-4,1e-3 --max-pairs 2000000 --maxiter 100 \
  --device cpu --seeds 0,1,2 --epochs 40 --batch-pairs 8192 --lr 1e-3 --wd 1e-4 \
  --val-ids data/processed/full_chart_val_unseen_ids.txt
echo "[fc_arms] DONE $(date +%F' '%T)"
