#!/bin/bash
#SBATCH -p debug
#SBATCH -J f180-lp-smoke
#SBATCH -o logs/f180_lp_smoke_%j.out
#SBATCH -e logs/f180_lp_smoke_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:20:00
set -uo pipefail
REPO="${REPO:-$HOME/DCR}"
cd "$REPO" || exit 1
PY="${PY:-$HOME/venvs/torch-cu128/bin/python}"
export PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SPLIT="$REPO/data/processed/step1_h4c_fixed180_a995_split.parquet"
RUN="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/smoke_lp/s1"
mkdir -p "$RUN" logs
"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available()
PY

"$PY" scripts/step2_chart_encoder.py \
  --task teacher --init d2v \
  --ckpt "$REPO/runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt" \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --freeze topk --unfreeze-blocks 4 \
  --split-table "$SPLIT" --osu-dir "$REPO/data/osu_cache" \
  --window-sec 16 --frame-hz 100 --sigma-ms 8 --min-valid-sec 1 \
  --windows-per-chart 4 --max-windows 24 \
  --players-per-batch 4 --charts-per-player 6 --rank-weighting pair \
  --pair-views 1200 --max-steps 4 --patience 0 --eval-every 0 \
  --log-every 1 --save-every 0 --lr-encoder 5e-5 --lr-head 5e-4 \
  --teacher-signature "$REPO/results/d2v_e1_e3/teacher/f180/signature.parquet" \
  --teacher-weight 1.0 --teacher-dim 1 --aux mean --align-aux-head \
  --seed 0 --device cuda --out-dir "$RUN" \
  --pool lp --lp-power 8 --loss gauss \
  --init-lp-w "$REPO/results/unified/fixed180_a995_s1/p_lp/p1/fit.json" \
  --snapshot-views 500 --snapshot-eval --no-save-optimizer || exit 1
echo "=== smoke done ==="; date