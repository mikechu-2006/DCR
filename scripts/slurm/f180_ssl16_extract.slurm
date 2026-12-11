#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J f180-ssl16-win
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/fixed180_60s/ssl16_win_%j.out
#SBATCH -e logs/fixed180_60s/ssl16_win_%j.err
#
# Frozen-window features from the ARCHIVED 16 s SSL checkpoint (a20d, step 15,940)
# for the "pretrained-model readout" comparison with the 60 s SSL readout.
# Protocol matches the DCR baseline: train cap 24 windows, val/test uncapped.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR:$HOME/DCR/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
CKPT=.tmp_shared/f180/a20d_w.pt
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
OUT=results/fixed180_60s/probe16_ssl
mkdir -p "$OUT" logs/fixed180_60s
echo "[ssl16win] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
echo "[ssl16win] ETA: 158,151 windows (train cap24 / val+test uncapped) ~ 40-70 min"
"$PY" scripts/embed_pretrained_windows.py \
  --ckpt "$CKPT" --split-table "$SPLIT" --osu-dir data/osu_cache \
  --window-sec 16 --max-windows-by-split train=24,val=0,test=0 \
  --batch-windows 64 --device cuda --out-dir "$OUT"
sha256sum "$OUT"/win_*.npz > "$OUT/sha256.txt" 2>/dev/null || true
cat "$OUT/manifest.json"
echo "[ssl16win] DONE $(date '+%F %T')"
