#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-probe-ext
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --array=0-2
#SBATCH -o logs/d2v_e1_e3/probe_extract_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/probe_extract_%A_%a.err
#
# Frozen full-chart content extraction for the 2026-11-29 probe.
#   0 = window24 (B1r: reproduce the Linear-arm 24-window content)
#   1 = blockdiag (B2: full-chart, 16 s blocks independent)
#   2 = sliding   (B3: full-chart, +/-384-token sliding window)
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
CKPT=runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt
case "${SLURM_ARRAY_TASK_ID}" in
  0) MODE=window24;  OUT=data/processed/chart_content_d2v_a20d_full_window24.parquet ;;
  1) MODE=blockdiag; OUT=data/processed/chart_content_d2v_a20d_full_blockdiag.parquet ;;
  2) MODE=sliding;   OUT=data/processed/chart_content_d2v_a20d_full_sliding.parquet ;;
  *) echo "bad task"; exit 2 ;;
esac
echo "[probe-ext] mode=${MODE} out=${OUT} start=$(date +%H:%M:%S)"
$PY scripts/extract_full_chart_content.py \
  --ckpt "$CKPT" --config data2vec_main/configs/audio_style_a20.yaml \
  --osu-dir data/osu_cache --max-frames 38400 --attn-mode "${MODE}" --window 384 \
  --device cuda --out "$OUT"
echo "[probe-ext] mode=${MODE} DONE=$(date +%H:%M:%S)"
