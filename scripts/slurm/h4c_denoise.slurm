#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-denoise
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/d2v_e1_e3/denoise_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/denoise_%A_%a.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$HOME/DCR/scripts${PYTHONPATH:+:$PYTHONPATH}"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
RUN=${DCR_DENOISE_RUN:-results/h4c_denoise/s1}
CODE=${DCR_DENOISE_CODE:-scripts}
SEEDS=(0 1 2)
ARMS=(best equal2 repeat)
IDX=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$((IDX % 3))]}
SEED=${SEEDS[$((IDX / 3))]}
OUT="$RUN/neural/$ARM/seed$SEED"
EXTRA=()
SPLIT="$RUN/data/split.parquet"
if [[ "${DCR_DENOISE_SMOKE:-0}" == 1 ]]; then
  OUT="$RUN/smoke/$ARM/seed$SEED"
  EXTRA=(--max-steps 4)
  SPLIT="$RUN/data/smoke_split.parquet"
fi
mkdir -p "$OUT"
"$PY" "$CODE/h4c_denoise_train.py" --arm "$ARM" --targets "$RUN/data/targets.npz" \
  --task rank --init d2v --config data2vec_main/configs/audio_style_a20.yaml \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --freeze topk --unfreeze-blocks 4 --align-aux-head \
  --split-table "$SPLIT" --osu-dir data/osu_cache \
  --window-sec 16 --frame-hz 100 --windows-per-chart 4 --max-windows 24 \
  --players-per-batch 4 --charts-per-player 6 --pair-views "${PAIR_VIEWS:-1000000}" \
  --rank-weighting record --patience 0 --eval-every 0 --save-every 0 --log-every 100 \
  --lr-encoder 5e-5 --lr-head 5e-4 --bf16 --device cuda --seed "$SEED" \
  --no-save-optimizer --out-dir "$OUT" "${EXTRA[@]}"
