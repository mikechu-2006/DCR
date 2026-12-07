#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-probe-track
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH --array=0-2
#SBATCH -o logs/d2v_e1_e3/probe_track_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/probe_track_%A_%a.err
#
# Track-collapse probe (2026-11-29 follow-up).  All 16 s windows of a chart are
# encoded by the shared pretrained stem, grouped and averaged *before* the
# frozen trunk, so the trunk always runs on 800 tokens with the pretrained
# 0..799 positions (no PE extrapolation).
#   0 = full collapse, no cap      (B4a: mean-then-encode, all K)
#   1 = full collapse, cap 24      (B4a24: exact comparison with Linear)
#   2 = groups of 2 tracks, no cap (B4c: equal-compute control)
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
CKPT=runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt
CONFIG=data2vec_main/configs/audio_style_a20.yaml
case "${SLURM_ARRAY_TASK_ID}" in
  0) NAME=trackmean;   ARGS="--track-group 0 --max-windows 0" ;;
  1) NAME=trackmean24; ARGS="--track-group 0 --max-windows 24" ;;
  2) NAME=trackg2;     ARGS="--track-group 2 --max-windows 0" ;;
  *) echo "bad task"; exit 2 ;;
esac
OUT=data/processed/chart_content_d2v_a20d_${NAME}.parquet
echo "[probe-track] task=${SLURM_ARRAY_TASK_ID} name=${NAME} start=$(date +%H:%M:%S)"
$PY scripts/extract_full_chart_content.py --ckpt "$CKPT" --config "$CONFIG" \
  --osu-dir data/osu_cache --attn-mode track $ARGS --device cuda \
  --limit 50 --strict --out /tmp/${NAME}_smoke.parquet
$PY scripts/extract_full_chart_content.py --ckpt "$CKPT" --config "$CONFIG" \
  --osu-dir data/osu_cache --attn-mode track $ARGS --device cuda \
  --strict --out "$OUT"
echo "[probe-track] name=${NAME} DONE=$(date +%H:%M:%S)"
