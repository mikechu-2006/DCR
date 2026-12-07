#!/bin/bash
set -euo pipefail
cd /data2/wenhao/DCR
export PYTHONPATH=/data2/wenhao/DCR:/data2/wenhao/DCR/data2vec_main
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/finetune_transformer
mkdir -p "$OUT" logs
echo "[launch] host=$(hostname) date=$(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES" | tee logs/finetune_transformer.log
.venv/bin/python scripts/fit_core_readout.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --chart-lengths data/processed/h4c_a20d_window_notes.parquet \
  --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
  --out-dir "$OUT" \
  --arm transformer \
  --pretrain results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/pretrain/best.pt \
  --max-steps 15000 --val-every 500 --save-every 5000 \
  --batch-views 128 --train-pairs 2000000 \
  --lr 3e-4 --mean-lr 5e-5 --weight-decay 1e-3 \
  --warmup 100 --freeze-mean 100 \
  --device cuda --bf16 --replay-charts 2 2>&1 | tee -a logs/finetune_transformer.log
echo "[done] date=$(date '+%F %T')" | tee -a logs/finetune_transformer.log
