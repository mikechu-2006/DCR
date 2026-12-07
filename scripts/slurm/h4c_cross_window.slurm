#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-h4c-cw
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --array=0-1
#SBATCH -o logs/d2v_e1_e3/cw_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/cw_%A_%a.err
#
# Hierarchical cross-window experiment (docs/plans/2026-11-28_hierarchical_cross_window_plan.md).
#
#   STAGE=0  Stage 0: precompute the frozen a20d window vectors for train/val/test
#   STAGE=1  Stage 1: B0 pilot, level 1 frozen, all <=24 windows, 1M pair views
#   STAGE=2  Stage 2: array 0 = B (no ext), array 1 = B + EXT token + skip
#
# Stage 2 trains and then scores both budgets (300k snapshot + last) in the same
# job, like scripts/slurm/h4c_behavior.slurm.  Stage 0/1 must be submitted with
# --array=0.
#
# Env overrides: SEED (split), MODEL_SEED, PAIR_VIEWS, SNAPSHOT, MAX_WINDOWS,
# TAG (output suffix), BUDGETS, STAGE.
#
# Smoke example (debug queue, ~10 min):
#   STAGE=2 PAIR_VIEWS=20000 SNAPSHOT=10000 MAX_WINDOWS=4 TAG=_smoke \
#     sbatch --array=0 -p debug scripts/slurm/h4c_cross_window.slurm
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
SEED="${SEED:-1}"
MODEL_SEED="${MODEL_SEED:-0}"
STAGE="${STAGE:?set STAGE=0|1|2}"
PAIR_VIEWS="${PAIR_VIEWS:-1000000}"
SNAPSHOT="${SNAPSHOT:-300000}"
MAX_WINDOWS="${MAX_WINDOWS:-24}"
TAG="${TAG:-}"
BUDGETS="${BUDGETS:-300k 1m}"
SPLIT="data/processed/step1_h4c_s${SEED}.parquet"
SSL="runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt"
CACHE="data/processed/h4c_a20d_window_vectors"
# Stage 2 initialises level 2 from the Stage-1 B0 pilot (plan section 6.1), so a
# cold 6.3M-param level 2 never has to be trained while the encoder is fine-tuned.
INIT_CROSS="${INIT_CROSS:-runs/d2v_e1_e3/h4c/a20d/b0/B0${TAG}/s${SEED}/last.pt}"
mkdir -p logs/d2v_e1_e3

echo "[$(date +%H:%M:%S)] host=$(hostname) stage=${STAGE} task=${SLURM_ARRAY_TASK_ID} seed=${SEED} model_seed=${MODEL_SEED} views=${PAIR_VIEWS} max_windows=${MAX_WINDOWS} tag=${TAG}"

case "${STAGE}" in
  0)
    $PY scripts/precompute_window_vectors.py \
      --ckpt "${SSL}" --config data2vec_main/configs/audio_style_a20_b.yaml \
      --split-table "${SPLIT}" --splits train,val,test \
      --max-windows "${MAX_WINDOWS}" --batch-charts 16 --device cuda \
      --out-dir "${CACHE}${TAG}"
    echo "[$(date +%H:%M:%S)] STAGE0_DONE"
    ;;
  1)
    # array 0 = B0 (cross-window level 2), array 1 = B0mean (mean-pool control).
    # Same frozen level-1 cache, same recipe, so the only difference is whether
    # the window vectors are combined by the level-2 Transformer or by the
    # valid-window-weighted mean of the C/D arms.
    case "${SLURM_ARRAY_TASK_ID}" in
      0) LEVEL2=cross; SUF="" ;;
      1) LEVEL2=mean;  SUF="mean" ;;
      *) echo "bad SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} for STAGE=1"; exit 2 ;;
    esac
    LEVEL2="${LEVEL2_OVERRIDE:-${LEVEL2}}"
    # RUN names the pilot run (default B0); variants such as the mean-anchored
    # level 2 reuse the same frozen cache, so the cache path must not follow TAG.
    RUN="${RUN:-B0}"
    TRAIN="runs/d2v_e1_e3/h4c/a20d/b0/${RUN}${SUF}${TAG}/s${SEED}"
    mkdir -p "${TRAIN}"
    echo "[$(date +%H:%M:%S)] B0 pilot level2=${LEVEL2} train=${TRAIN}"
    $PY scripts/step2_cross_window.py --task rank --level1 frozen --level2 "${LEVEL2}" \
      --window-cache "${CACHE}${CACHE_TAG:-${TAG}}" \
      --config data2vec_main/configs/audio_style_a20_b.yaml \
      --split-table "${SPLIT}" --osu-dir data/osu_cache \
      --window-sec 16 --frame-hz 100 --windows-per-chart "${MAX_WINDOWS}" \
      --max-windows "${MAX_WINDOWS}" \
      --players-per-batch 4 --charts-per-player 6 --pair-views "${PAIR_VIEWS}" \
      --rank-weighting pair --snapshot-pair-views "${SNAPSHOT}" \
      --patience 0 --eval-every 0 --save-every 0 --export-checkpoint last \
      --log-every 200 --lr-head 5e-4 --wd-head 0.05 \
      --bf16 --device cuda --seed "${MODEL_SEED}" --no-save-optimizer \
      --out-dir "${TRAIN}"
    echo "[$(date +%H:%M:%S)] STAGE1_DONE"
    ;;
  2)
    case "${SLURM_ARRAY_TASK_ID}" in
      0) ARM=B;     CFG=audio_style_a20_b.yaml ;;
      1) ARM=B_ext; CFG=audio_style_a20_b_ext.yaml ;;
      *) echo "bad SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} for STAGE=2"; exit 2 ;;
    esac
    TRAIN="runs/d2v_e1_e3/h4c/a20d/train/${ARM}${TAG}/s${SEED}"
    mkdir -p "${TRAIN}"
    INIT_ARGS=()
    if [ -f "${INIT_CROSS}" ]; then
      INIT_ARGS=(--init-cross "${INIT_CROSS}")
    else
      echo "WARNING: no level-2 init at ${INIT_CROSS}; starting level 2 from scratch"
    fi
    echo "[$(date +%H:%M:%S)] train arm=${ARM} cfg=${CFG} init_cross=${INIT_ARGS[*]:-none}"
    $PY scripts/step2_cross_window.py --task rank --level1 ft \
      --ckpt "${SSL}" --config "data2vec_main/configs/${CFG}" \
      --freeze topk --unfreeze-blocks 4 \
      --split-table "${SPLIT}" --osu-dir data/osu_cache \
      --window-sec 16 --frame-hz 100 --windows-per-chart 4 \
      --max-windows "${MAX_WINDOWS}" \
      --players-per-batch 4 --charts-per-player 6 --pair-views "${PAIR_VIEWS}" \
      --rank-weighting pair --snapshot-pair-views "${SNAPSHOT}" \
      --patience 0 --eval-every 0 --save-every 0 --export-checkpoint last \
      --log-every 50 --lr-encoder 5e-5 --lr-head 5e-4 \
      --wd-encoder 0.01 --wd-head 0.05 \
      --bf16 --device cuda --seed "${MODEL_SEED}" --no-save-optimizer \
      --repeat-eval 2 --eval-batch-charts 8 ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
      --out-dir "${TRAIN}"
    echo "[$(date +%H:%M:%S)] arm=${ARM} train DONE"
    for BUDGET in ${BUDGETS}; do
      CKPT="${TRAIN}/last.pt"
      if [ "${BUDGET}" = 300k ]; then CKPT="${TRAIN}/views_${SNAPSHOT}.pt"; fi
      OUT="runs/d2v_e1_e3/h4c/a20d/${BUDGET}/${ARM}${TAG}/s${SEED}"
      mkdir -p "${OUT}"
      echo "[$(date +%H:%M:%S)] score arm=${ARM} budget=${BUDGET} ckpt=${CKPT}"
      $PY scripts/step2_cross_window.py --score-only \
        --config "data2vec_main/configs/${CFG}" --checkpoint "${CKPT}" \
        --split-table "${SPLIT}" --osu-dir data/osu_cache \
        --window-sec 16 --frame-hz 100 --max-windows "${MAX_WINDOWS}" \
        --rank-weighting pair --repeat-eval 2 \
        --device cuda --seed "${MODEL_SEED}" --out-dir "${OUT}"
    done
    echo "[$(date +%H:%M:%S)] arm=${ARM} CROSS_DONE"
    ;;
  *)
    echo "bad STAGE=${STAGE}"; exit 2 ;;
esac