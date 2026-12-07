#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-tp-stageA
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/d2v_e1_e3/tp_stageA_%A.out
#SBATCH -e logs/d2v_e1_e3/tp_stageA_%A.err
#
# Stage A: active-set linear head on the sparse per-token cache.
# Smoke: sbatch -p debug -t 00:30:00 --export=ALL,OUT_DIR=/tmp/tp_stageA_smoke,FIT_PAIRS=5000,MAX_OUTER=1,POLISH=2 scripts/slurm/h4c_threshold_probe.slurm
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/threshold_probe/s1}
DELTAS=${DELTAS:-0.01,0.02,0.035,0.05,0.1,0.2,1.0}
LAMS=${LAMS:-1e-3,1e-2}
FIT_PAIRS=${FIT_PAIRS:-4001284}
MAX_OUTER=${MAX_OUTER:-8}
POLISH=${POLISH:-30}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[$(date +%H:%M:%S)] host=$(hostname) job=$SLURM_JOB_ID out=$OUT deltas=$DELTAS lams=$LAMS"
$PY scripts/probe_threshold_pool.py \
  --token-cache data/processed/h4c_a20d_token_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --deltas "$DELTAS" --lams "$LAMS" --fit-pairs "$FIT_PAIRS" \
  --max-outer "$MAX_OUTER" --polish-steps "$POLISH" --seed 0 \
  --out-dir "$OUT"
echo "[$(date +%H:%M:%S)] DONE job=$SLURM_JOB_ID"
