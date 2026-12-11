#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J f180-60s-d300k
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o logs/fixed180_60s/d300k_%j.out
#SBATCH -e logs/fixed180_60s/d300k_%j.err
#
# S2 of docs/plans/2026-12-10_fixed180_60s_long_context.md
# D300k behaviour finetune from the 60 s SSL checkpoint (same flags as the
# archived 16 s D arm, only config / window-sec / init change).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR:$HOME/DCR/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
SSL=runs/fixed180_60s/pretrain/a20d60/checkpoints/last.pt
OUT=runs/fixed180_60s/train/D300k/s1
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
mkdir -p "$OUT" logs/fixed180_60s
echo "[d300k60] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
echo "[d300k60] ETA: 300k pair views / 7,198 steps ~ 4.5-6 h on one A800"
echo "[d300k60] convergence checkpoints: views_50000/100000/.../300000 (model+head, no opt)"
echo "[d300k60] overfit curve: train_log.jsonl val_nll every 1,000 steps + d_val per snapshot"
$PY scripts/step2_chart_encoder.py \
  --task teacher --init d2v \
  --config data2vec_main/configs/audio_style_a20_60s.yaml \
  --ckpt "$SSL" \
  --split-table "$SPLIT" --osu-dir data/osu_cache \
  --window-sec 60 --frame-hz 100 --windows-per-chart 4 --max-windows 24 \
  --players-per-batch 4 --charts-per-player 6 --rank-weighting pair \
  --freeze topk --unfreeze-blocks 4 --align-aux-head \
  --teacher-signature results/d2v_e1_e3/teacher/f180/signature.parquet \
  --aux mean --teacher-dim 1 --teacher-weight 1.0 \
  --pair-views 300000 \
  --snapshot-views 50000,100000,150000,200000,250000,300000 --snapshot-eval \
  --lr-encoder 5e-5 --lr-head 5e-4 --wd-encoder 0.01 --wd-head 0.05 \
  --hid 256 --dropout 0.1 --grad-clip 1.0 --bf16 --seed 0 --device cuda \
  --patience 0 --eval-every 1000 --save-every 0 --log-every 50 \
  --skip-final-export --no-save-optimizer --export-checkpoint last \
  --out-dir "$OUT"
echo "[d300k60] DONE $(date '+%F %T')"
