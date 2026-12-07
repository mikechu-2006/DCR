#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-h4c-std
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --array=0-1
#SBATCH -o logs/d2v_e1_e3/std_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/std_%A_%a.err
#
# H4c standard-Transformer control, both arms from random init, full FT:
#   0 = T_conv  : 20ch, existing 3-conv front-end (a20d architecture, no pretrain)
#   1 = T_patch : 20ch, non-overlapping 2-frame linear patch embed + same trunk
# Same H4c s1 split, 1M pair views, K=4/24 windows, lr 5e-5/5e-4, seed 0,
# no early stop, export last.  The only difference is the stem; the trunk init
# is shared via model.trunk_init_seed.
#
# Env overrides (for a fast smoke): PAIR_VIEWS, SNAPSHOT, TAG, MAX_WINDOWS,
# BUDGETS.  Defaults are the real run.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
SEED="${SEED:-1}"
MODEL_SEED="${MODEL_SEED:-0}"
PAIR_VIEWS="${PAIR_VIEWS:-1000000}"
SNAPSHOT="${SNAPSHOT:-300000}"
TAG="${TAG:-}"
MAX_WINDOWS="${MAX_WINDOWS:-24}"
BUDGETS="${BUDGETS:-300k 1m}"
case "${SLURM_ARRAY_TASK_ID}" in
  0) ARM=T_conv;  CFG=audio_style_a20_rand.yaml ;;
  1) ARM=T_patch; CFG=audio_style_a20_patch.yaml ;;
  *) echo "bad SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"; exit 2 ;;
esac
TRAIN="runs/d2v_e1_e3/h4c/a20d/train/${ARM}${TAG}/s${SEED}"
mkdir -p "${TRAIN}" logs/d2v_e1_e3
echo "[$(date +%H:%M:%S)] host=$(hostname) arm=${ARM}${TAG} cfg=${CFG} seed=${SEED} model_seed=${MODEL_SEED} views=${PAIR_VIEWS} start"
COMMON=(
  --task rank --init random --config "data2vec_main/configs/${CFG}" --freeze none
  --split-table "data/processed/step1_h4c_s${SEED}.parquet" --osu-dir data/osu_cache
  --window-sec 16 --frame-hz 100 --windows-per-chart 4 --max-windows "${MAX_WINDOWS}"
  --players-per-batch 4 --charts-per-player 6 --pair-views "${PAIR_VIEWS}"
  --rank-weighting pair --snapshot-pair-views "${SNAPSHOT}"
  --patience 0 --eval-every 0 --save-every 0 --export-checkpoint last
  --log-every 50 --lr-encoder 5e-5 --lr-head 5e-4
  --bf16 --device cuda --seed "${MODEL_SEED}" --no-save-optimizer
  --out-dir "${TRAIN}"
)
$PY scripts/step2_chart_encoder.py "${COMMON[@]}"
echo "[$(date +%H:%M:%S)] arm=${ARM}${TAG} train DONE"
for BUDGET in ${BUDGETS}; do
  CKPT="${TRAIN}/last.pt"
  if [ "${BUDGET}" = 300k ]; then CKPT="${TRAIN}/views_300000.pt"; fi
  OUT="runs/d2v_e1_e3/h4c/a20d/${BUDGET}/${ARM}${TAG}/s${SEED}"
  mkdir -p "${OUT}"
  echo "[$(date +%H:%M:%S)] score arm=${ARM}${TAG} budget=${BUDGET} ckpt=${CKPT}"
  $PY scripts/step2_chart_encoder.py --task rank --score-only \
    --config "data2vec_main/configs/${CFG}" --checkpoint "${CKPT}" \
    --split-table "data/processed/step1_h4c_s${SEED}.parquet" \
    --rank-weighting pair --osu-dir data/osu_cache --max-windows "${MAX_WINDOWS}" --repeat-eval 2 \
    --device cuda --seed "${MODEL_SEED}" --out-dir "${OUT}"
done
echo "[$(date +%H:%M:%S)] arm=${ARM}${TAG} STD_DONE"
