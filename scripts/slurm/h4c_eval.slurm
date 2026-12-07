#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-h4c-eval
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH -t 00:29:00
#SBATCH -o logs/d2v_e1_e3/eval_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/eval_%A_%a.err
#
# behaviour_arm_eval for one budget of the E1/E3 s1 matrix.  Runs on debug
# (30 min cap) because i64m512u has multi-hour CPU queues.
# env ATTR=a19d|a20d  BUDGET=300k|1m
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=$HOME/.conda/envs/DCR/bin/python
ATTR="${ATTR:?set ATTR}"
BUDGET="${BUDGET:?set BUDGET}"
SEED="${SEED:-1}"
EVAL_TAG="${EVAL_TAG:-}"
SPLIT=data/processed/step1_h4c_s${SEED}.parquet
OUT=results/d2v_e1_e3/h4c/${ATTR}/${BUDGET}/s${SEED}${EVAL_TAG}
mkdir -p "$OUT" logs/d2v_e1_e3
BOOTSTRAP="${BOOTSTRAP:-2000}"
REUSE_FLAG=""
if [ "${REUSE:-0}" = "1" ]; then REUSE_FLAG="--reuse"; fi
if [ "${PAIRS_OVERRIDE:-__default__}" = "none" ]; then
  PAIRS=""
elif [ -n "${PAIRS_OVERRIDE:-}" ]; then
  PAIRS="${PAIRS_OVERRIDE}"
else
  PAIRS="D:C,C:B,C:A,D:A"
fi
ARMS="${ARMS_OVERRIDE:-A,B,C,D}"
if [ -z "${ARMS_OVERRIDE:-}" ] && [ "$BUDGET" = 1m ] && \
   [ -d "runs/d2v_e1_e3/h4c/$ATTR/$BUDGET/Linear/s1" ]; then
  ARMS=A,B,C,D,Linear
  PAIRS=D:C,C:B,C:A,D:A,C:Linear,D:Linear
fi
echo "[$(date +%H:%M:%S)] host=$(hostname) eval attr=$ATTR seed=$SEED budget=$BUDGET arms=$ARMS"
$PY scripts/behavior_arm_eval.py \
  --runs "runs/d2v_e1_e3/h4c/$ATTR/$BUDGET" \
  --split-table "$SPLIT" --split-seed "$SEED" --arms "$ARMS" --pairs "$PAIRS" \
  --bootstrap "$BOOTSTRAP" --seed 0 $REUSE_FLAG \
  --cache-dir results/d2v_e1_e3/h4c/cache/s1 \
  --out-dir "$OUT"
echo "[$(date +%H:%M:%S)] EVAL_DONE attr=$ATTR budget=$BUDGET"
