#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J fcp-array
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --array=0-4
#SBATCH -o logs/full_chart_pretrain_%A_%a.out
#SBATCH -e logs/full_chart_pretrain_%A_%a.err
#
# Five-arm pretraining array: D256, S256-G/L, S512-G/L.
# Each task prints a planned ETA at start and a measured ETA every 50 steps.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
case "${SLURM_ARRAY_TASK_ID}" in
  0) ARM=d256;  MH=10.5 ;;
  1) ARM=s256g; MH=6.0 ;;
  2) ARM=s256l; MH=6.0 ;;
  3) ARM=s512g; MH=8.0 ;;
  4) ARM=s512l; MH=8.0 ;;
  *) echo "bad array task"; exit 2 ;;
esac
SEED=${SEED:-0}
OUT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/${ARM}/s${SEED}
mkdir -p "$OUT" logs/full_chart_pretrain
echo "[fcp-array] host=$(hostname) job=${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} arm=$ARM seed=$SEED"
echo "[fcp-array] out=$OUT epochs=10 max_hours=$MH start=$(date +%F' '%T) partition=$SLURM_JOB_PARTITION"
echo "[fcp-array] ETA: planned max ${MH}h; d256 ~0.32, s256 ~0.06, s512 ~0.21 EFLOP (10 ep, 4x fwd)"
$PY - <<'PY'
import torch
print('[fcp-array] torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
PY
RESUME=()
if [ -f "$OUT/checkpoints/last.pt" ]; then RESUME=(--resume "$OUT/checkpoints/last.pt"); fi
$PY scripts/pretrain_full_chart.py --arm "$ARM" --out-dir "$OUT" --epochs 10 \
  --batch-size 2 --grad-accum 2 --num-workers 8 \
  --max-hours "$MH" --device cuda --seed "$SEED" --save-every 1 "${RESUME[@]}"
echo "[fcp-array] DONE arm=$ARM job=${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} $(date +%F' '%T)"
