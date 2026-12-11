#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J f180-60s-win
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/fixed180_60s/win60_%j.out
#SBATCH -e logs/fixed180_60s/win60_%j.err
#
# S3 of docs/plans/2026-12-10_fixed180_60s_long_context.md
# Frozen-window extraction: train cap 7 (420 s), val/test uncapped.
# Expected windows 38,748 / 4,404 / 4,760 = 47,912 (21.84 PFLOP forward).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR:$HOME/DCR/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
CKPT=runs/fixed180_60s/train/D300k/s1/views_300000.pt
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
OUT=results/fixed180_60s/win60
mkdir -p "$OUT" logs/fixed180_60s
echo "[win60] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
echo "[win60] ETA: 47,912 windows ~ 1.5 h on one A800 (attention-dominated)"
$PY scripts/embed_pretrained_windows.py \
  --ckpt "$CKPT" \
  --split-table "$SPLIT" --osu-dir data/osu_cache \
  --window-sec 60 --max-windows-by-split train=7,val=0,test=0 \
  --batch-windows 16 --device cuda --out-dir "$OUT"
sha256sum "$OUT"/win_*.npz > "$OUT/sha256.txt"
echo "[win60] expected counts: train=38748 val=4404 test=4760"
cat "$OUT/manifest.json"
echo "[win60] DONE $(date '+%F %T')"
