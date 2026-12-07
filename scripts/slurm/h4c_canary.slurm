#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-h4c-canary
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:25:00
#SBATCH -o logs/d2v_e1_e3/canary_%j.out
#SBATCH -e logs/d2v_e1_e3/canary_%j.err
#
# 25-minute canary: validate HPC staging + attribute trainer + snapshot +
# score-only with the existing D-protocol a19d checkpoint (NOT an H4c result;
# only a plumbing smoke, see implementation plan §5.1).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=$HOME/.conda/envs/DCR/bin/python
OUT=runs/d2v_e1_e3/canary
mkdir -p "$OUT" logs/d2v_e1_e3
$PY scripts/step2_chart_encoder.py --task teacher --aux mean --teacher-dim 1 --teacher-weight 1.0 \
  --teacher-signature results/d2v_e1_e3/teacher/s1/signature.parquet \
  --init d2v --config data2vec_main/configs/audio_style_a19.yaml \
  --ckpt data2vec_main/runs/attr_d/a19d/checkpoints/last.pt \
  --freeze topk --unfreeze-blocks 4 --align-aux-head \
  --split-table data/processed/step1_h4c_s1.parquet --osu-dir data/osu_cache \
  --window-sec 16 --frame-hz 100 --players-per-batch 2 --charts-per-player 2 \
  --windows-per-chart 1 --pair-views 8 --max-steps 3 --snapshot-pair-views 2 \
  --patience 0 --eval-every 0 --save-every 0 --log-every 1 --device cuda --seed 0 \
  --no-save-optimizer --out-dir "$OUT"
$PY scripts/step2_chart_encoder.py --task rank --score-only --config data2vec_main/configs/audio_style_a19.yaml \
  --checkpoint "$OUT/views_2.pt" --split-table data/processed/step1_h4c_s1.parquet \
  --osu-dir data/osu_cache --max-windows 24 --repeat-eval 2 --device cuda --seed 0 \
  --out-dir "$OUT/score_smoke"
echo "[$(date +%H:%M:%S)] CANARY_DONE"
