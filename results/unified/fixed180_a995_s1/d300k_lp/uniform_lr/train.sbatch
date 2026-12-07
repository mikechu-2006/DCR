#!/bin/bash
set -euo pipefail
repo=$1
trainer=$2
cache=$3
output=$4
learning_rate=${5:-0.001}
python=$HOME/venvs/torch-cu128/bin/python
power=$((1 << SLURM_ARRAY_TASK_ID))
threads=$SLURM_CPUS_PER_TASK

cd "$repo"
export PYTHONPATH="$repo/scripts:$repo/data2vec_main"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$threads" OMP_NUM_THREADS="$threads"
exec "$python" "$trainer" \
    --ckpt runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt \
    --win-dir "$cache" \
    --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
    --powers "$power" --loss bt --lr "$learning_rate" --wd 1e-4 \
    --steps 300 --eval-every 10 --patience 80 --calibrate-val \
    --threads "$threads" --out-dir "$output/p$power"
