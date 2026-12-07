#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J fccapcpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH -t 00:15:00
#SBATCH -o logs/fccapcpu_%A_%a.out
#SBATCH -e logs/fccapcpu_%A_%a.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=24
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python
CKPT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/checkpoints/best.pt
RUN=results/short_chart_caps_210_60_20261205
$PY scripts/short_chart_caps/extract_cpu.py --ckpt "$CKPT" --run "$RUN" --cap "$CAP" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "${SHARDS:-1}" ${EXTRA_ARGS:-}
