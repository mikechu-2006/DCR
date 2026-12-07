#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J fcp
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/full_chart_pretrain_%x_%j.out
#SBATCH -e logs/full_chart_pretrain_%x_%j.err
#
# Full-chart data2vec pretraining for one arm.  Submit with:
#   ARM=d256 OUT_DIR=... sbatch --export=ALL,ARM=d256,OUT_DIR=... scripts/slurm/full_chart_pretrain.slurm
#   ARM=s512g ... sbatch --time=06:00:00 ...
#
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ARM=${ARM:?set ARM=d256|s256g|s256l|s512g|s512l}
SEED=${SEED:-0}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/${ARM}/s${SEED}}
EPOCHS=${EPOCHS:-10}
MAX_HOURS=${MAX_HOURS:-10.5}
LIMIT_CHARTS=${LIMIT_CHARTS:-0}
LIMIT_STEPS=${LIMIT_STEPS:-0}
BATCH_SIZE=${BATCH_SIZE:-2}
GRAD_ACCUM=${GRAD_ACCUM:-2}
mkdir -p "$OUT" logs/full_chart_pretrain
RESUME=()
if [ -f "$OUT/checkpoints/last.pt" ]; then RESUME=(--resume "$OUT/checkpoints/last.pt"); fi
EXTRA=()
if [ "$LIMIT_CHARTS" -gt 0 ]; then EXTRA+=(--limit-charts "$LIMIT_CHARTS"); fi
if [ "$LIMIT_STEPS" -gt 0 ]; then EXTRA+=(--limit-steps "$LIMIT_STEPS"); fi

echo "[fcp] host=$(hostname) job=${SLURM_JOB_ID:-none} arm=$ARM seed=$SEED"
echo "[fcp] out=$OUT epochs=$EPOCHS max_hours=$MAX_HOURS limit_charts=$LIMIT_CHARTS limit_steps=$LIMIT_STEPS"
echo "[fcp] start=$(date +%F' '%T) partition=$SLURM_JOB_PARTITION"
echo "[fcp] ETA: planned max ${MAX_HOURS}h; d256 ~0.32 EFLOP, s256 ~0.06 EFLOP, s512 ~0.21 EFLOP (10 ep, 4x fwd)"
$PY - <<'PY'
import torch
print('[fcp] torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
PY
$PY scripts/pretrain_full_chart.py \
  --arm "$ARM" --out-dir "$OUT" --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --num-workers 8 \
  --max-hours "$MAX_HOURS" --device cuda --seed "$SEED" \
  "${RESUME[@]}" "${EXTRA[@]}"
echo "[fcp] DONE arm=$ARM job=${SLURM_JOB_ID:-none} $(date +%F' '%T)"
