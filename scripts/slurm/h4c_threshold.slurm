#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-tp-extract
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/d2v_e1_e3/tp_extract_%A.out
#SBATCH -e logs/d2v_e1_e3/tp_extract_%A.err
#
# Per-token a20d state extraction for the threshold-pooling Stage A.
# Light/debug smoke:  sbatch -p debug -t 00:30:00 --export=ALL,SPLITS=train,LIMIT=20,OUT_DIR=data/processed/_tp_smoke scripts/slurm/h4c_threshold.slurm
# Full run (default SPLITS=train,val,test): sbatch --export=ALL scripts/slurm/h4c_threshold.slurm
# Single split:       sbatch --export=ALL,SPLITS=val scripts/slurm/h4c_threshold.slurm
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
SPLITS="${SPLITS:-train,val,test}"
OUT_DIR="${OUT_DIR:-data/processed/h4c_a20d_token_states}"
LIMIT="${LIMIT:-0}"
DTYPE="${DTYPE:-fp16}"
BATCH="${BATCH:-8}"
EXTRA=()
if [ "$LIMIT" != "0" ]; then EXTRA+=(--limit-charts "$LIMIT"); fi
mkdir -p logs/d2v_e1_e3 "$OUT_DIR"
echo "[$(date +%H:%M:%S)] host=$(hostname) job=$SLURM_JOB_ID splits=$SPLITS limit=$LIMIT out=$OUT_DIR"
$PY scripts/extract_token_states.py \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --config data2vec_main/configs/audio_style_a20_b.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --osu-dir data/osu_cache --splits "$SPLITS" --out-dir "$OUT_DIR" \
  --dtype "$DTYPE" --device cuda --batch-charts "$BATCH" "${EXTRA[@]}"
echo "[$(date +%H:%M:%S)] DONE job=$SLURM_JOB_ID"
