#!/bin/bash
# Wait for the two window-extraction shards, then run the SOTA eval.
set -uo pipefail
cd /home/mikechu/Documents/Projects/DCR
P0=165951; P1=165952
while kill -0 $P0 2>/dev/null || kill -0 $P1 2>/dev/null; do sleep 60; done
echo "[after] extraction finished $(date)" 
ls -la results/benchmark/d300k_win/*.npz || { echo "no npz"; exit 1; }
python3 scripts/benchmark_sota_linear_eval.py \
  --win-dir results/benchmark/d300k_win \
  --out-dir results/benchmark/eval_sota_linear \
  --bootstrap 1000 --threads 8 > results/benchmark/eval_sota_linear.log 2>&1
echo "[after] eval exit=$? $(date)"
