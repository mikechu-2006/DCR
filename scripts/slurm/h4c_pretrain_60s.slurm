#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J f180-60s-ssl
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o logs/fixed180_60s/ssl_%j.out
#SBATCH -e logs/fixed180_60s/ssl_%j.err
#
# S1 of docs/plans/2026-12-10_fixed180_60s_long_context.md
# 60 s SSL pretraining: a20d recipe with only data.window_sec 16 -> 60.
# 12,767 charts / batch 16 = 797 step/epoch x 20 = 15,940 steps (same as 16 s).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
OUT=runs/fixed180_60s/pretrain/a20d60
mkdir -p "$OUT" logs/fixed180_60s
echo "[ssl60] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
echo "[ssl60] ETA: 15,940 steps; estimate 3-6 h on one A800 (60 s windows)"
echo "[ssl60] convergence checkpoints: step_0002000 ... step_014000 (model+ema, no optimizer) + last.pt"
echo "[ssl60] loss curve: metrics.jsonl every 50 steps"
echo "[ssl60] config data2vec_main/configs/audio_style_a20_60s.yaml"
$PY scripts/hash_init.py --config data2vec_main/configs/audio_style_a20_60s.yaml --out "$OUT/init_hash.json"
$PY -m d2v_main.train \
  --config data2vec_main/configs/audio_style_a20_60s.yaml \
  --ids-file data2vec_main/splits/h4c/pretrain_ids.txt \
  --osu-dir data/osu_cache \
  --epochs 20 --batch-size 16 --num-workers 6 --seed 0 --device cuda \
  --log-every 50 --save-every 2000 --no-save-optimizer --out-dir "$OUT"
echo "[ssl60] DONE $(date '+%F %T')"
