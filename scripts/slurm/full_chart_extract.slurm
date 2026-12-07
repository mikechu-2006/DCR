#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J fcembed
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/full_chart_embed_%j.out
#SBATCH -e logs/full_chart_embed_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
CKPT=${CKPT:?set CKPT=.../last.pt}
OUT=${OUT_DIR:?set OUT_DIR=.../emb}
BATCH=${BATCH_SIZE:-4}
mkdir -p "$OUT" logs
echo "[fcembed] host=$(hostname) job=${SLURM_JOB_ID:-none} ckpt=$CKPT out=$OUT start=$(date +%F' '%T)"
echo "[fcembed] ETA: 15.8k segments forward; expected <30 min on one A800"
$PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$OUT" \
  --batch-size "$BATCH" --num-workers 8 --device cuda
echo "[fcembed] DONE $(date +%F' '%T)"
