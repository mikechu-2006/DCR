#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-a20shuf-probe
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o logs/d2v_e1_e3/a20shuf_probe_%j.out
#SBATCH -e logs/d2v_e1_e3/a20shuf_probe_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=$HOME/.conda/envs/DCR/bin/python
C=data/processed/chart_content_d2v_a20shuf-mclean.parquet
OUT=results/d2v_attr_d_cached/a20shuf/setp4_5seed
mkdir -p "$OUT" logs/d2v_e1_e3
test -f "$C" || { echo "missing $C"; exit 3; }
$PY scripts/run_p2_p4_multiseed.py --protocols p4 --seeds 1,2,3,4,5 \
  --models linear,linear_extra \
  --content-path "$C" --signal-table data/processed/rank_signals_1k.parquet \
  --split-p4 data/processed/step1_mclean25_p4sets_cached \
  --out-dir "$OUT" --threads 8
echo "[$(date +%H:%M:%S)] A20SHUF_PROBE_DONE"
