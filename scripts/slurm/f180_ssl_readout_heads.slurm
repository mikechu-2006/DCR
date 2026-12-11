#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J f180-ssl-heads
#SBATCH -n 30
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o logs/fixed180_60s/ssl_heads_%j.out
#SBATCH -e logs/fixed180_60s/ssl_heads_%j.err
#
# 5 random-init pair-objective ChartHead fits on the PRETRAINED encoders:
#   16 s SSL (a20d, archived last.pt) and 60 s SSL (a20d60 last.pt, probe cache).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR:$HOME/DCR/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/hpc2hdd/home/dsaa2012_056/venvs/dcr/bin/python
BASE=results/fixed180_60s
SLIM=$BASE/d300k_logs/slim_views250k.pt
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
mkdir -p "$BASE/runs_ssl16" "$BASE/runs_ssl60" "$BASE/logs"
echo "[sslheads] host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
for s in 0 1 2 3 4; do
  OUT="$BASE/runs_ssl16/head_s$s"; mkdir -p "$OUT"
  ( "$PY" scripts/fit_charthead_lp.py --ckpt "$SLIM" --win-dir "$BASE/probe16_ssl" \
      --split-table "$SPLIT" --powers 2 --init random --seed "$s" \
      --steps 300 --eval-every 10 --patience 80 --lr 1e-3 --wd 1e-4 \
      --calibrate-val --threads 3 --out-dir "$OUT" > "$BASE/logs/ssl16_s$s.log" 2>&1 ) &
done
for s in 0 1 2 3 4; do
  OUT="$BASE/runs_ssl60/head_s$s"; mkdir -p "$OUT"
  ( "$PY" scripts/fit_charthead_lp.py --ckpt "$SLIM" --win-dir "$BASE/probe/last" \
      --split-table "$SPLIT" --powers 2 --init random --seed "$s" \
      --steps 300 --eval-every 10 --patience 80 --lr 1e-3 --wd 1e-4 \
      --calibrate-val --threads 3 --out-dir "$OUT" > "$BASE/logs/ssl60_s$s.log" 2>&1 ) &
done
wait
echo "[sslheads] fits returned $(date '+%F %T')"
for s in 0 1 2 3 4; do tail -1 "$BASE/logs/ssl16_s$s.log"; done
for s in 0 1 2 3 4; do tail -1 "$BASE/logs/ssl60_s$s.log"; done
echo "[sslheads] DONE $(date '+%F %T')"
