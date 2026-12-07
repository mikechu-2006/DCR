#!/bin/bash
set -euo pipefail
cd /root/DCR
export PYTHONPATH=/root/DCR/data2vec_main:/root/DCR
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/miniconda3/bin/python
L=logs/f180
mkdir -p "$L" results/d2v_e1_e3/teacher/f180 runs/d2v_e1_e3/h4c/fixed180_a995
rm -f "$L/DONE" "$L/FAIL"
trap 'echo "FAIL line $LINENO $(date)" > "$L/FAIL"' ERR
echo "[f180] start $(date)" | tee "$L/pipeline.log"

$PY scripts/step2_teacher_signature.py --fit   --train-table data/processed/step1_h4c_fixed180_a995_split.parquet   --tag f180 --dim 8 --epochs 60 --device cpu   --reference-players 64 --min-pairs 30 --holdout-frac 0.2 --seed 0   --out results/d2v_e1_e3/teacher/f180/signature.parquet   --json results/d2v_e1_e3/teacher/f180/signature.json 2>&1 | tee "$L/teacher.log"
echo "[f180] teacher done $(date)" | tee -a "$L/pipeline.log"

ARM=runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1
$PY scripts/step2_chart_encoder.py --task teacher --aux mean   --teacher-dim 1 --teacher-weight 1.0   --teacher-signature results/d2v_e1_e3/teacher/f180/signature.parquet   --init d2v --config data2vec_main/configs/audio_style_a20.yaml   --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt   --freeze topk --unfreeze-blocks 4 --align-aux-head   --split-table data/processed/step1_h4c_fixed180_a995_split.parquet   --osu-dir data/osu_cache   --window-sec 16 --frame-hz 100 --windows-per-chart 4 --max-windows 24   --players-per-batch 4 --charts-per-player 6 --pair-views 1000000   --rank-weighting pair --snapshot-pair-views 300000   --patience 0 --eval-every 0 --save-every 0 --export-checkpoint last   --log-every 50 --lr-encoder 5e-5 --lr-head 5e-4   --bf16 --device cuda --seed 0 --no-save-optimizer --out-dir "$ARM" 2>&1 | tee "$L/train.log"
echo "[f180] train done $(date)" | tee -a "$L/pipeline.log"

mkdir -p runs/d2v_e1_e3/h4c/fixed180_a995/1m/D/s1
cp "$ARM/d_val.parquet" "$ARM/d_test.parquet" "$ARM/metrics.json" runs/d2v_e1_e3/h4c/fixed180_a995/1m/D/s1/

$PY scripts/step2_chart_encoder.py --task rank --score-only   --config data2vec_main/configs/audio_style_a20.yaml   --checkpoint "$ARM/views_300000.pt"   --split-table data/processed/step1_h4c_fixed180_a995_split.parquet   --rank-weighting pair --osu-dir data/osu_cache --max-windows 24 --repeat-eval 2   --device cuda --seed 0   --out-dir runs/d2v_e1_e3/h4c/fixed180_a995/300k/D/s1 2>&1 | tee "$L/score_300k.log"
echo "[f180] score300k done $(date)" | tee -a "$L/pipeline.log"

echo "DONE $(date)" > "$L/DONE"
echo "[f180] ALL DONE $(date)" | tee -a "$L/pipeline.log"
