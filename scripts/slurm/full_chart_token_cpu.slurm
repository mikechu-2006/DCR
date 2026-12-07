#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J fc_tokcpu
#SBATCH -n 64
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/full_chart_tokcpu_%A_%a.out
#SBATCH -e logs/full_chart_tokcpu_%A_%a.err
#SBATCH --array=0-63
#
# CPU extraction of per-token chart states via the explicit banded attention
# forward (dcr/full_chart_cpu.py).  Sharded by beatmap_id % 64.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=64 MKL_NUM_THREADS=64
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
CKPT=$ROOT/s512l/s0/checkpoints/best.pt
OUT=$ROOT/s512l/s0/token_states_v2
mkdir -p "$OUT" logs
echo "[fc_tokcpu] host=$(hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID} start=$(date +%F' '%T)"
echo "[fc_tokcpu] ETA: 1/64 of 117M tokens on 64 cores, expect 10-30 min"
$PY scripts/extract_full_chart_token_states.py --ckpt "$CKPT" --out-dir "$OUT" \
  --batch-size 4 --num-workers 4 --device cpu --threads 64 --cpu-attn banded --cpu-bf16 1 \
  --num-shards 64 --shard-index "$SLURM_ARRAY_TASK_ID"
echo "[fc_tokcpu] DONE task=${SLURM_ARRAY_TASK_ID} $(date +%F' '%T)"
