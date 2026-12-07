#!/bin/bash
set -euo pipefail
cd /root/DCR
export PYTHONPATH=/root/DCR/data2vec_main:/root/DCR
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32
PY=/root/miniconda3/bin/python
mkdir -p logs results/d2v_e1_e3/teacher/f180smoke
$PY scripts/step2_teacher_signature.py --fit   --train-table data/processed/step1_h4c_fixed180_a995_split.parquet   --tag f180smoke --dim 8 --epochs 2 --device cpu   --reference-players 8 --min-pairs 10 --holdout-frac 0.2 --seed 0   --out results/d2v_e1_e3/teacher/f180smoke/signature.parquet   --json results/d2v_e1_e3/teacher/f180smoke/signature.json > logs/f180_smoke_teacher.log 2>&1
echo SMOKE_TEACHER_DONE
