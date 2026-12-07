#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J f180-d300k-gauss150
#SBATCH -o logs/f180_mean_gauss_%j.out
#SBATCH -e logs/f180_mean_gauss_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#
# D300k native mean+ChartHead, only BT -> Gaussian, 150k pair views.
set -uo pipefail
REPO="${REPO:-$HOME/DCR}"
cd "$REPO" || exit 1
PY="${PY:-$HOME/venvs/torch-cu128/bin/python}"
export PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SPLIT="$REPO/data/processed/step1_h4c_fixed180_a995_split.parquet"
TEACHER="$REPO/results/d2v_e1_e3/teacher/f180/signature.parquet"
D_CKPT="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt"
RUN="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/B3_mean_gauss/s1"
mkdir -p "$RUN" logs
echo "=== job ${SLURM_JOB_ID:-local} on $(hostname) ==="; date
"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available()
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$PY" scripts/step2_chart_encoder.py \
  --task teacher --init d2v \
  --ckpt "$D_CKPT" --init-head-from-ckpt "$D_CKPT" \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --freeze topk --unfreeze-blocks 4 \
  --split-table "$SPLIT" --split-col split --osu-dir "$REPO/data/osu_cache" \
  --window-sec 16 --frame-hz 100 --sigma-ms 8 --min-valid-sec 1 \
  --windows-per-chart 4 --max-windows 24 \
  --players-per-batch 4 --charts-per-player 6 --rank-weighting pair \
  --pair-views 150000 --row-views 0 --max-steps 0 --epochs 30 --patience 0 \
  --eval-every 0 --log-every 50 --save-every 0 \
  --lr-encoder 5e-5 --lr-head 5e-4 --wd-encoder 0.01 --wd-head 0.05 \
  --grad-clip 1.0 --hid 256 --hid-event 128 --dropout 0.1 --bf16 \
  --teacher-signature "$TEACHER" --teacher-weight 1.0 --teacher-dim 1 \
  --aux mean --hold-event tail --align-aux-head \
  --seed 0 --device cuda --out-dir "$RUN" \
  --pool mean --loss gauss \
  --snapshot-views 25000,50000,75000,100000,125000,150000 --snapshot-eval \
  --no-save-optimizer || exit 1
echo "=== done ==="; date