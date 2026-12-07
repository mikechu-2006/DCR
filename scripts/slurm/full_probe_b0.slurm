#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-probe-b0
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o logs/d2v_e1_e3/probe_b0_%j.out
#SBATCH -e logs/d2v_e1_e3/probe_b0_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
$PY scripts/step2_chart_encoder.py --task rank --score-only \
  --checkpoint runs/d2v_e1_e3/h4c/a20d/train/T_conv/s1/last.pt \
  --config data2vec_main/configs/audio_style_a20_rand.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --rank-weighting pair --osu-dir data/osu_cache \
  --max-windows 0 --repeat-eval 2 --device cuda --seed 0 \
  --out-dir runs/d2v_e1_e3/h4c/a20d/1m/T_conv/s1_nocap
echo "[b0] DONE"
