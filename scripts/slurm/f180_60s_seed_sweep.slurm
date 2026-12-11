#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J f180-60s-seeds
#SBATCH -n 32
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o logs/fixed180_60s/seeds_%j.out
#SBATCH -e logs/fixed180_60s/seeds_%j.err
#
# ChartHead MLP-seed variance test for the 60 s D300k frozen readout.
# Seeds 0-4 = the pre-registered 5-head ensemble; seeds 5-9 = extra sweep used
# only to estimate the seed-to-seed variance (test record NLL, val NLL beta=1).
# Input is the D300k frozen-window cache (win60); 10 fits run in parallel.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR:$HOME/DCR/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
BASE=results/fixed180_60s
SLIM=$BASE/d300k_logs/slim_views300k.pt
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
mkdir -p "$BASE/runs" "$BASE/logs" "$BASE/runs/seed_sweep"
echo "[seeds] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
echo "[seeds] ETA: 10 fits x 300 steps in parallel, ~15-30 min"
for s in 0 1 2 3 4 5 6 7 8 9; do
  if [ "$s" -lt 5 ]; then OUT="$BASE/runs/head_s$s"; else OUT="$BASE/runs/seed_sweep/head_s$s"; fi
  mkdir -p "$OUT"
  LOG="$BASE/logs/head_s$s.log"
  ( "$PY" scripts/fit_charthead_lp.py --ckpt "$SLIM" --win-dir "$BASE/win60" \
      --split-table "$SPLIT" --powers 2 --init random --seed "$s" \
      --steps 300 --eval-every 10 --patience 80 --lr 1e-3 --wd 1e-4 \
      --calibrate-val --threads 3 --out-dir "$OUT" > "$LOG" 2>&1 ) &
done
wait
echo "[seeds] all fits returned $(date '+%F %T')"
for s in 0 1 2 3 4 5 6 7 8 9; do
  if [ "$s" -lt 5 ]; then OUT="$BASE/runs/head_s$s"; else OUT="$BASE/runs/seed_sweep/head_s$s"; fi
  echo "=== seed $s: $(ls "$OUT"/head_p2.pt 2>/dev/null || echo MISSING) ==="
  tail -1 "$BASE/logs/head_s$s.log"
done
echo "[seeds] DONE $(date '+%F %T')"
