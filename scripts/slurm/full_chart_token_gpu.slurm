#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J fc_tok
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 00:25:00
#SBATCH -o logs/full_chart_token_%A_%a.out
#SBATCH -e logs/full_chart_token_%A_%a.err
#SBATCH --array=0-1
#
# Per-token chart states (h_i, p_i) for arm C, sharded by beatmap_id % 2.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
CKPT=$ROOT/s512l/s0/checkpoints/best.pt
OUT=$ROOT/s512l/s0/token_states
mkdir -p "$OUT" logs
echo "[fc_tok] host=$(hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID} start=$(date +%F' '%T)"
echo "[fc_tok] ETA: ~16k segments / 2 shards, expect 5-12 min per shard on A800"
$PY scripts/extract_full_chart_token_states.py --ckpt "$CKPT" --out-dir "$OUT" \
  --batch-size 4 --num-workers 8 --device cuda --num-shards 2 --shard-index "$SLURM_ARRAY_TASK_ID"
echo "[fc_tok] DONE task=${SLURM_ARRAY_TASK_ID} $(date +%F' '%T)"
