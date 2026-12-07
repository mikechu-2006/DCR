#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J fctokens
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/fctokens_%A_%a.out
#SBATCH -e logs/fctokens_%A_%a.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python
CKPT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/checkpoints/best.pt
$PY scripts/long_chart_uncapped/tokens.py --ckpt "$CKPT" --out "${OUT:-results/long_chart_uncapped_20261204}/split_tokens" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "${SHARDS:-1}" ${EXTRA_ARGS:-}
