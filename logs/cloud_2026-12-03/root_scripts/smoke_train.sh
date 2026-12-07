#!/bin/bash
set -euo pipefail
cd /root/DCR
export PYTHONPATH=/root/DCR/data2vec_main:/root/DCR
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/miniconda3/bin/python
mkdir -p logs
$PY scripts/step2_chart_encoder.py --task teacher --aux mean   --teacher-dim 1 --teacher-weight 1.0   --teacher-signature results/d2v_e1_e3/teacher/s1/signature.parquet   --init d2v --config data2vec_main/configs/audio_style_a20.yaml   --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt   --freeze topk --unfreeze-blocks 4 --align-aux-head   --split-table data/processed/step1_h4c_fixed180_a995_split.parquet   --osu-dir data/osu_cache   --window-sec 16 --frame-hz 100 --windows-per-chart 4 --max-windows 24   --players-per-batch 4 --charts-per-player 6 --pair-views 1000   --rank-weighting pair --snapshot-pair-views 500   --patience 0 --eval-every 0 --save-every 0 --export-checkpoint last   --log-every 5 --lr-encoder 5e-5 --lr-head 5e-4   --bf16 --device cuda --seed 0 --no-save-optimizer   --out-dir runs/d2v_e1_e3/h4c/fixed180_a995/smoke/D/s1 > logs/f180_smoke_train.log 2>&1
echo SMOKE_TRAIN_DONE
