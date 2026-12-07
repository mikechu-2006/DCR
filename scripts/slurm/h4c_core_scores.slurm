#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-core-scores
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/d2v_e1_e3/core_scores_%A.out
#SBATCH -e logs/d2v_e1_e3/core_scores_%A.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
$PY scripts/export_core_scores.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --w-e2 results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/w_e2.npy \
  --out results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/core_test_e2.parquet
