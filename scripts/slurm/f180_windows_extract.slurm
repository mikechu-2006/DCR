#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-f180-win
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/f180_win_%A.out
#SBATCH -e logs/f180_win_%A.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
mkdir -p logs results/d2v_e1_e3/h4c/fixed180_a995/pretrained_windows
$PY scripts/embed_pretrained_windows.py \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
  --osu-dir data/osu_cache \
  --out-dir results/d2v_e1_e3/h4c/fixed180_a995/pretrained_windows \
  --max-windows 24 --device cuda
echo "[win] job done $(date)"
