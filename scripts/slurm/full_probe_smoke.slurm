#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J dcr-probe-smoke
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o logs/d2v_e1_e3/probe_smoke_%j.out
#SBATCH -e logs/d2v_e1_e3/probe_smoke_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
CKPT=runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt
OUTDIR=runs/d2v_e1_e3/probe_smoke
mkdir -p "$OUTDIR"
COMMON=(--ckpt "$CKPT" --config data2vec_main/configs/audio_style_a20.yaml \
  --osu-dir data/osu_cache --max-frames 38400 --limit 10 --device cuda)
$PY scripts/extract_full_chart_content.py "${COMMON[@]}" --attn-mode window24 \
  --out "$OUTDIR/full_window24_smoke.parquet"
$PY scripts/extract_full_chart_content.py "${COMMON[@]}" --attn-mode blockdiag \
  --out "$OUTDIR/full_blockdiag_smoke.parquet"
$PY scripts/extract_full_chart_content.py "${COMMON[@]}" --attn-mode sliding --window 384 \
  --out "$OUTDIR/full_sliding_smoke.parquet"
echo "[smoke] DONE"
