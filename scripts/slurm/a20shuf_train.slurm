#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-a20shuf-ssl
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/d2v_e1_e3/a20shuf_train_%j.out
#SBATCH -e logs/d2v_e1_e3/a20shuf_train_%j.err
#
# Track B: attribute-channel shuffle negative control (group-roll inside the
# attribute block).  Same D protocol as a20d; closes the biggest open gap of
# docs/d2v_attr_results.md §3.3 before the combined claims are written.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=$HOME/.conda/envs/DCR/bin/python
OUT=data2vec_main/runs/attr_d/a20shuf
mkdir -p "$OUT" logs/d2v_e1_e3
PYTHONPATH=data2vec_main $PY -m d2v_main.train \
  --config data2vec_main/configs/audio_style_a20_shuf.yaml \
  --ids-file data2vec_main/splits/mapset_holdout/pretrain_ids.txt \
  --osu-dir data/osu_cache --epochs 20 --batch-size 16 --num-workers 6 \
  --seed 0 --device cuda --log-every 50 --save-every 0 --out-dir "$OUT"
echo "[$(date +%H:%M:%S)] A20SHUF_TRAIN_DONE"
