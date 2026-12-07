#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J dcr-near-full
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/d2v_e1_e3/near_full_%A.out
#SBATCH -e logs/d2v_e1_e3/near_full_%A.err
#
# Full H4c s1: E0/E2 + near-threshold arms + active-set audit.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ARMS=${ARMS:-e0,e2,near_sq,near_lin}
# Slurm --export splits on commas; accept '+' as the arm delimiter.
ARMS=${ARMS//+/','}
SEED=${SEED:-0}
INIT=${INIT:-w0}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/near_threshold/s${SEED}}
NEAR_MARGIN=${NEAR_MARGIN:-0.1}
NEAR_LAMBDA=${NEAR_LAMBDA:-0.01}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[near-full] host=$(hostname) job=${SLURM_JOB_ID:-none} seed=$SEED init=$INIT out=$OUT start=$(date +%H:%M:%S)"
$PY scripts/probe_near_threshold.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --arms "$ARMS" --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed "$SEED" --init "$INIT" --save-audit \
  --near-margin "$NEAR_MARGIN" --near-lambda "$NEAR_LAMBDA" \
  --out-dir "$OUT"
PACKS=""; for a in $(echo "$ARMS" | tr ',' ' '); do PACKS="$PACKS,$a=$OUT/audit_${a}_test.npz"; done
PACKS=${PACKS#,}
$PY scripts/audit_active_set.py \
  --packs "$PACKS" --init "w0=$OUT/audit_init_test.npz" \
  --delta 0.035 --deltas 0.02,0.035,0.05,0.1 \
  --out "$OUT/audit_test.json" --out-csv "$OUT/audit_test.csv"
echo "[near-full] DONE job=${SLURM_JOB_ID:-none} $(date +%H:%M:%S)"
