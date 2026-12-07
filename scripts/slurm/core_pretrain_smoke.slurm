#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-core-pre-smoke
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/d2v_e1_e3/core_pretrain_smoke_%A.out
#SBATCH -e logs/d2v_e1_e3/core_pretrain_smoke_%A.err
#
# 30-min debug smoke: CUDA/BF16 path, 40 charts, 3 optimizer steps.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/smoke}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[core-pre-smoke] host=$(hostname) job=$SLURM_JOB_ID out=$OUT start=$(date +%F' '%T)"
$PY scripts/pretrain_core_readout.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --chart-lengths data/processed/h4c_a20d_window_notes.parquet \
  --split-table data/processed/step1_h4c_s1.parquet \
  --out-dir "$OUT" \
  --epochs 1 --batch-segments 8 --max-steps 3 \
  --dim 512 --layers 12 --heads 8 --ff-mult 4 \
  --lr 2e-4 --weight-decay 0.01 --warmup-frac 0.05 \
  --ratio 0.20 --spans 1,2,4 \
  --limit-charts 40 --stats-rows 200000 --val-mod 20 --val-segments 16 \
  --save-every 1 --log-every 1 \
  --device cuda --bf16
echo "[core-pre-smoke] DONE job=$SLURM_JOB_ID $(date +%F' '%T)"
