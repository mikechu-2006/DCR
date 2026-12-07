#!/bin/bash
set -euo pipefail
cd /root/DCR
export PYTHONPATH=/root/DCR/data2vec_main:/root/DCR
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/miniconda3/bin/python
mkdir -p logs/diag
for tag in 1m 300k; do
  CKPT=runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/last.pt
  [ "$tag" = 300k ] && CKPT=runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt
  OUT=runs/d2v_e1_e3/h4c/fixed180_a995/diag/train_score_$tag
  echo "[diag] score $tag $(date)" | tee -a logs/diag/score_train.log
  $PY scripts/step2_chart_encoder.py --task rank --score-only     --config data2vec_main/configs/audio_style_a20.yaml --checkpoint "$CKPT"     --split-table data/processed/train_score_split.parquet     --rank-weighting pair --osu-dir data/osu_cache --max-windows 24 --repeat-eval 1     --device cuda --seed 0 --out-dir "$OUT" 2>&1 | tee -a logs/diag/score_train.log
done
echo "[diag] DONE $(date)" | tee -a logs/diag/score_train.log
