#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J f180-d300k-lp
#SBATCH -o logs/f180_d300k_lp_%j.out
#SBATCH -e logs/f180_d300k_lp_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#
# A: frozen D 300k encoder + Lp p=8, BT and Gaussian readouts.
set -uo pipefail
REPO="${REPO:-$HOME/DCR}"
cd "$REPO" || exit 1
PY="${PY:-$HOME/venvs/torch-cu128/bin/python}"
export PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

D_CKPT="${D_CKPT:-$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt}"
WIN="${WIN:-$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/d300k_win}"
OUT="${OUT:-$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/d300k_lp}"
RES="${RES:-$REPO/results/unified/fixed180_a995_s1/d300k_lp}"
SPLIT="$REPO/data/processed/step1_h4c_fixed180_a995_split.parquet"
mkdir -p "$WIN" "$OUT" "$RES" logs

echo "=== job ${SLURM_JOB_ID:-local} on $(hostname) ==="; date
"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "no GPU"
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== extract D300k windows ==="
"$PY" scripts/embed_pretrained_windows.py --ckpt "$D_CKPT" --out-dir "$WIN" \
    --split-table "$SPLIT" --osu-dir "$REPO/data/osu_cache" \
    --max-windows 24 --batch-charts 8 --device cuda || exit 1

echo "=== p=1 BT init ==="
"$PY" scripts/fit_lp_probe.py --win-dir "$WIN" --split-table "$SPLIT" \
    --out-dir "$OUT/p1_bt" --power 1 --loss bt --lam 1e-3 --maxiter 200 \
    --threads 8 --device cpu || exit 1

for p in 8; do
  for loss in bt gauss; do
    echo "=== p=$p loss=$loss ==="
    "$PY" scripts/fit_lp_probe.py --win-dir "$WIN" --split-table "$SPLIT" \
        --out-dir "$OUT/p${p}_${loss}" --power "$p" --loss "$loss" --lam 1e-3 \
        --init-w "$OUT/p1_bt/fit.json" --maxiter 120 --threads 8 --device cpu || exit 1
  done
done

for arm in p8_bt p8_gauss; do
  echo "=== ext5 eval $arm ==="
  "$PY" scripts/eval_d_ext5_fixed180.py --split-table "$SPLIT" \
      --d-val "$OUT/$arm/d_val.parquet" --d-test "$OUT/$arm/d_test.parquet" \
      --out-dir "$RES/${arm}_ext5" --bootstrap-reps 600 || exit 1
done

echo "=== done ==="; date