#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J a20dgrid
#SBATCH -n 8
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH -o logs/a20d_grid_%j.out
#SBATCH -e logs/a20d_grid_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python
EMB=data/processed/full_chart_baseline_a20d_h4c_v2
$PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB"   --out-dir "$EMB/probe_ext/mean-gaussian" --head mean --pool mean --mode gaussian   --max-pairs 2000000 --lam-grid 1e-4,1e-3,1e-2,1e-1 --maxiter 400
