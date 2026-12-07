#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J f180-lp-b2
#SBATCH -o logs/f180_lp_b2_%j.out
#SBATCH -e logs/f180_lp_b2_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#
# B2: Lp p=8 + 300k additional views from D 300k.  LOSS=bt|gauss.
set -uo pipefail
REPO="${REPO:-$HOME/DCR}"
cd "$REPO" || exit 1
PY="${PY:-$HOME/venvs/torch-cu128/bin/python}"
LOSS="${LOSS:-bt}"
export PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

SPLIT="$REPO/data/processed/step1_h4c_fixed180_a995_split.parquet"
TEACHER="$REPO/results/d2v_e1_e3/teacher/f180/signature.parquet"
INITW="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/d300k_lp/p1_bt/fit.json"
RUN="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/B2_${LOSS}/s1"
mkdir -p "$RUN" logs

if [ ! -f "$INITW" ]; then
  echo "missing $INITW; run A first" >&2
  exit 1
fi

echo "=== job ${SLURM_JOB_ID:-local} on $(hostname) loss=$LOSS ==="; date
"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "no GPU"
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$PY" scripts/step2_chart_encoder.py \
  --task teacher --init d2v \
  --ckpt "$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt" \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --freeze topk --unfreeze-blocks 4 \
  --split-table "$SPLIT" --split-col split --osu-dir "$REPO/data/osu_cache" \
  --window-sec 16 --frame-hz 100 --sigma-ms 8 --min-valid-sec 1 \
  --windows-per-chart 4 --max-windows 24 \
  --players-per-batch 4 --charts-per-player 6 --rank-weighting pair \
  --pair-views 300000 --row-views 0 --max-steps 0 --epochs 30 --patience 0 \
  --eval-every 0 --log-every 50 --save-every 0 \
  --lr-encoder 5e-5 --lr-head 5e-4 --wd-encoder 0.01 --wd-head 0.05 \
  --grad-clip 1.0 --hid 256 --hid-event 128 --dropout 0.1 --bf16 \
  --teacher-signature "$TEACHER" --teacher-weight 1.0 --teacher-dim 1 \
  --aux mean --hold-event tail --align-aux-head \
  --seed 0 --device cuda --out-dir "$RUN" \
  --pool lp --lp-power 8 --loss "$LOSS" --init-lp-w "$INITW" \
  --snapshot-views 50000,100000,150000,200000,250000,300000 --snapshot-eval \
  --no-save-optimizer || exit 1

echo "=== done ==="; date