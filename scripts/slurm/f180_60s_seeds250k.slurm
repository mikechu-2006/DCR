#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J f180-60s-seeds250k
#SBATCH -n 24
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/fixed180_60s/seeds250k_%j.out
#SBATCH -e logs/fixed180_60s/seeds250k_%j.err
#
# Sensitivity readout: 5 random-init ChartHead p=2 on the views_250000.pt
# frozen-window cache (val-best D snapshot), used only as an overfitting
# sensitivity check against the pre-registered views_300000.pt arm.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR:$HOME/DCR/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
BASE=results/fixed180_60s
SLIM=$BASE/d300k_logs/slim_views250k.pt
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
mkdir -p "$BASE/runs250k" "$BASE/logs"
echo "[seeds250k] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
for s in 0 1 2 3 4; do
  OUT="$BASE/runs250k/head_s$s"
  mkdir -p "$OUT"
  ( "$PY" scripts/fit_charthead_lp.py --ckpt "$SLIM" --win-dir "$BASE/win60_250k" \
      --split-table "$SPLIT" --powers 2 --init random --seed "$s" \
      --steps 300 --eval-every 10 --patience 80 --lr 1e-3 --wd 1e-4 \
      --calibrate-val --threads 4 --out-dir "$OUT" > "$BASE/logs/head250k_s$s.log" 2>&1 ) &
done
wait
echo "[seeds250k] fits returned $(date '+%F %T')"
for s in 0 1 2 3 4; do tail -1 "$BASE/logs/head250k_s$s.log"; done
echo "[seeds250k] DONE $(date '+%F %T')"
