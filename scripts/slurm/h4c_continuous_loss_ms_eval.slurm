#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J dcr-cont-ms-eval
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/d2v_e1_e3/cont_ms_eval_%A.out
#SBATCH -e logs/d2v_e1_e3/cont_ms_eval_%A.err
#
# Evaluate the 25 array outputs: per-seed rank-v1 metrics + paired bootstrap,
# then aggregate across seeds.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/continuous_loss/ms
ARMS="b0 t0 b2 t2 t2h"
mkdir -p "$ROOT" logs/d2v_e1_e3
for seed in 0 1 2 3 4; do
  d="$ROOT/s$seed"
  mkdir -p "$d"
  for arm in $ARMS; do
    case "$arm" in
      b0|t0) agg=mean ;;
      *) agg=threshold ;;
    esac
    ln -sf "../${arm}_s${seed}/x_${arm}_${agg}_val.parquet" "$d/x_${arm}_${agg}_val.parquet"
    ln -sf "../${arm}_s${seed}/x_${arm}_${agg}_test.parquet" "$d/x_${arm}_${agg}_test.parquet"
  done
  echo "[cont-ms-eval] seed=$seed start=$(date +%F' '%T)"
  $PY scripts/eval_continuous_loss.py \
    --out-dir "$d" \
    --split-table data/processed/step1_h4c_s1.parquet \
    --arms b0,t0,b2,t2,t2h --reference b2 --bootstrap 2000
  echo "[cont-ms-eval] seed=$seed done=$(date +%F' '%T)"
done
$PY scripts/aggregate_continuous_loss_ms.py --root "$ROOT" \
  --arms b0,t0,b2,t2,t2h --reference b2 --seeds 0,1,2,3,4
echo "[cont-ms-eval] DONE $(date +%F' '%T)"
