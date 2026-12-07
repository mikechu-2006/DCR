#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J fcext2
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o logs/full_chart_ext2_%A_%a.out
#SBATCH -e logs/full_chart_ext2_%A_%a.err
#SBATCH --array=0-4
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python
case "$SLURM_ARRAY_TASK_ID" in
  0) ARM=d256 ;;
  1) ARM=s256g ;;
  2) ARM=s256l ;;
  3) ARM=s512g ;;
  4) ARM=s512l ;;
  *) echo "bad array id"; exit 2 ;;
esac
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
CKPT=$ROOT/$ARM/s0/checkpoints/best.pt
OUT=$ROOT/$ARM/s0/post_v2/emb
mkdir -p "$OUT" logs
echo "[fcext2] host=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID arm=$ARM start=$(date +%F' '%T)"
echo "[fcext2] ETA: 15.9k segments, expected 5-10 min on one A800"
$PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$OUT"   --batch-size 4 --num-workers 8 --device cuda
echo "[fcext2] DONE arm=$ARM $(date +%F' '%T)"
