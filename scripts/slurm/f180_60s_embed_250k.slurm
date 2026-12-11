#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J f180-60s-win250k
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/fixed180_60s/win60_250k_%j.out
#SBATCH -e logs/fixed180_60s/win60_250k_%j.err
#
# Sensitivity checkpoint for the overfitting analysis: same frozen-window
# extraction as S3 but from views_250000.pt (best val NLL snapshot).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR:$HOME/DCR/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
CKPT=runs/fixed180_60s/train/D300k/s1/views_250000.pt
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
OUT=results/fixed180_60s/win60_250k
mkdir -p "$OUT" logs/fixed180_60s
echo "[win60_250k] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
"$PY" scripts/embed_pretrained_windows.py \
  --ckpt "$CKPT" --split-table "$SPLIT" --osu-dir data/osu_cache \
  --window-sec 60 --max-windows-by-split train=7,val=0,test=0 \
  --batch-windows 16 --device cuda --out-dir "$OUT"
sha256sum "$OUT"/win_*.npz > "$OUT/sha256.txt"
echo "[win60_250k] DONE $(date '+%F %T')"
