#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-tp-trace
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o logs/d2v_e1_e3/tp_trace_%A.out
#SBATCH -e logs/d2v_e1_e3/tp_trace_%A.err
#
# active-set trace: noteweight init -> first fixed-A convex logistic -> re-selections -> polish.
# Report per position segment: mean residual curve + share of the active judgement mass.
#   sbatch scripts/slurm/h4c_threshold_trace.slurm
#   sbatch --export=ALL,MAX_OUTER=3,POLISH=10 scripts/slurm/h4c_threshold_trace.slurm   # short
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/threshold_probe/s1}
DELTA=${DELTA:-0.1}
LAM=${LAM:-1e-3}
echo "[$(date +%H:%M:%S)] host=$(hostname) job=$SLURM_JOB_ID out=$OUT delta=$DELTA lam=$LAM max_outer=${MAX_OUTER:-8}"
$PY scripts/trace_threshold_active_set.py \
  --token-cache data/processed/h4c_a20d_token_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --w-noteweight "$OUT/w_noteweight_l0.001.npy" \
  --delta "$DELTA" --lam "$LAM" --fit-pairs "${FIT_PAIRS:-4001284}" \
  --max-outer "${MAX_OUTER:-8}" --polish-steps "${POLISH:-30}" \
  --out-dir "$OUT"
echo "[$(date +%H:%M:%S)] DONE job=$SLURM_JOB_ID"
