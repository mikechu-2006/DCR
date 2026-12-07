#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-h4c-eval-ms
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH -t 00:29:00
#SBATCH -o logs/d2v_e1_e3/evalms_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/evalms_%A_%a.err
#
# Multiseed C/D evaluation (seeds 2-5).  debug has a 30 min cap; one seed per job.
# env ATTR=a19d|a20d  SEED=2|3|4|5  BUDGET=1m
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=$HOME/.conda/envs/DCR/bin/python
ATTR="${ATTR:?}"; SEED="${SEED:?}"; BUDGET="${BUDGET:-1m}"
SPLIT=data/processed/step1_h4c_s${SEED}.parquet
OUT=results/d2v_e1_e3/h4c/${ATTR}/${BUDGET}/s${SEED}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[$(date +%H:%M:%S)] host=$(hostname) eval attr=$ATTR seed=$SEED budget=$BUDGET"
$PY scripts/behavior_arm_eval.py \
  --runs "runs/d2v_e1_e3/h4c/$ATTR/$BUDGET" \
  --split-table "$SPLIT" --split-seed "$SEED" --arms C,D --pairs D:C \
  --bootstrap 2000 --seed 0 \
  --cache-dir "results/d2v_e1_e3/h4c/cache/s$SEED" \
  --out-dir "$OUT"
echo "[$(date +%H:%M:%S)] EVAL_MS_DONE attr=$ATTR seed=$SEED"
