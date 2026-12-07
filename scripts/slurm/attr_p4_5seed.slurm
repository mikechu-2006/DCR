#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-attr-p4-5seed
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH --array=0-4
#SBATCH -o logs/d2v_e1_e3/attr_p4_5seed_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/attr_p4_5seed_%A_%a.err
#
# Track B: the missing 5-split-seed set-P4 accuracy numbers for the attribute
# line, using the existing cached-filtered splits + existing content tables.
# Output feeds the pending a19d-vs-a20d ATTR decision (docs/d2v_attr_results.md).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=$HOME/.conda/envs/DCR/bin/python
case "$SLURM_ARRAY_TASK_ID" in
  0) ARM=a0d ;; 1) ARM=a17d ;; 2) ARM=a19d ;; 3) ARM=a20d ;; 4) ARM=a21d ;;
  *) echo "bad array task"; exit 2 ;;
esac
C=data/processed/chart_content_d2v_${ARM}-mclean.parquet
OUT=results/d2v_attr_d_cached/${ARM}/setp4_5seed
mkdir -p "$OUT" logs/d2v_e1_e3
test -f "$C" || { echo "missing $C"; exit 3; }
echo "[$(date +%H:%M:%S)] host=$(hostname) arm=$ARM start"
$PY scripts/run_p2_p4_multiseed.py --protocols p4 --seeds 1,2,3,4,5 \
  --models linear,linear_extra \
  --content-path "$C" --signal-table data/processed/rank_signals_1k.parquet \
  --split-p4 data/processed/step1_mclean25_p4sets_cached \
  --out-dir "$OUT" --threads 8
echo "[$(date +%H:%M:%S)] arm=$ARM DONE"
