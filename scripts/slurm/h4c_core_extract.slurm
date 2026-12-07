#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-core-ext
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/d2v_e1_e3/core_extract_%A.out
#SBATCH -e logs/d2v_e1_e3/core_extract_%A.err
#
# Short-view 30-token core extraction (E0-E3 input cache).
# Smoke: sbatch -p debug -t 00:30:00 --export=ALL,LIMIT=16,OUT_DIR=/tmp/core_dbg scripts/slurm/h4c_core_extract.slurm
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
CKPT=${CKPT:-runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt}
OUT=${OUT_DIR:-data/processed/h4c_a20d_core_states}
LIMIT=${LIMIT:-0}
BATCH=${BATCH:-2048}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[core-ext] host=$(hostname) job=$SLURM_JOB_ID out=$OUT limit=$LIMIT start=$(date +%H:%M:%S)"
$PY scripts/extract_core_states.py \
  --ckpt "$CKPT" --config data2vec_main/configs/audio_style_a20_b.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --splits train,val,test --out-dir "$OUT" \
  --device cuda --batch-blocks "$BATCH" --limit-charts "$LIMIT" --log-every 500
echo "[core-ext] DONE job=$SLURM_JOB_ID $(date +%H:%M:%S)"
