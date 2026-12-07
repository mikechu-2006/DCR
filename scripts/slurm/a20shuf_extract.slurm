#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-a20shuf-ext
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/d2v_e1_e3/a20shuf_extract_%j.out
#SBATCH -e logs/d2v_e1_e3/a20shuf_extract_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=$HOME/.conda/envs/DCR/bin/python
mkdir -p logs/d2v_e1_e3
PYTHONPATH=data2vec_main $PY -m d2v_main.extract \
  --config data2vec_main/configs/audio_style_a20_shuf.yaml \
  --ckpt data2vec_main/runs/attr_d/a20shuf/checkpoints/last.pt \
  --ids-file data2vec_main/splits/mapset_holdout/eval_ids.txt \
  --osu-dir data/osu_cache --device cuda --batch-size 32 --num-workers 6 \
  --index-cache data2vec_main/cache/chart_index_100.json \
  --out data/processed/chart_content_d2v_a20shuf-mclean.parquet --tag d2v_a20shuf-mclean
echo "[$(date +%H:%M:%S)] A20SHUF_EXTRACT_DONE"
