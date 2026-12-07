#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-near-smoke
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o logs/d2v_e1_e3/near_smoke_%A.out
#SBATCH -e logs/d2v_e1_e3/near_smoke_%A.err
#
# Smoke: 100 train charts / 50 val+test charts, 3 outer rounds.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/near_threshold/smoke}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[near-smoke] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date +%H:%M:%S)"
$PY scripts/probe_near_threshold.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --arms e0,e2,near_sq,near_lin,near_sq_rand \
  --fit-pairs 100000 --max-outer 3 --polish-steps 5 \
  --limit-charts 100 --limit-eval-charts 50 \
  --near-margin 0.1 --near-lambda 0.01 --seed 0 --save-audit \
  --out-dir "$OUT"
$PY scripts/audit_active_set.py \
  --packs "e0=$OUT/audit_e0_test.npz,e2=$OUT/audit_e2_test.npz,near_sq=$OUT/audit_near_sq_test.npz,near_lin=$OUT/audit_near_lin_test.npz,near_sq_rand=$OUT/audit_near_sq_rand_test.npz" \
  --init "w0=$OUT/audit_init_test.npz" \
  --delta 0.035 --deltas 0.02,0.035,0.05,0.1 \
  --out "$OUT/audit_test.json" --out-csv "$OUT/audit_test.csv"
echo "[near-smoke] DONE job=${SLURM_JOB_ID:-none} $(date +%H:%M:%S)"
