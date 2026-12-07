#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-h4c-ssl
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --array=0-2
#SBATCH -o logs/d2v_e1_e3/pretrain_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/pretrain_%A_%a.err
#
# H4c self-supervised pretraining for docs/plans/2026-11-26_d2v_e1_e3_implementation.md
# array: 0 = 8ch control, 1 = a19d candidate, 2 = a20d candidate
# Only the two checkpoints that the behaviour arms actually consume are needed;
# the third candidate is cheap insurance for the pending ATTR decision.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=$HOME/.conda/envs/DCR/bin/python
case "$SLURM_ARRAY_TASK_ID" in
  0) NAME=base8; CFG=audio_style_base.yaml ;;
  1) NAME=a19d;  CFG=audio_style_a19.yaml ;;
  2) NAME=a20d;  CFG=audio_style_a20.yaml ;;
  *) echo "bad array task"; exit 2 ;;
esac
OUT=runs/d2v_e1_e3/h4c/pretrain/$NAME
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[$(date +%H:%M:%S)] host=$(hostname) name=$NAME start"
PYTHONPATH=data2vec_main $PY -m d2v_main.train \
  --config "data2vec_main/configs/$CFG" \
  --ids-file data2vec_main/splits/h4c/pretrain_ids.txt \
  --osu-dir data/osu_cache \
  --epochs 20 --batch-size 16 --num-workers 6 --seed 0 --device cuda \
  --log-every 50 --save-every 0 --out-dir "$OUT"
echo "[$(date +%H:%M:%S)] name=$NAME DONE"
