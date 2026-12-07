#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-f180-win
#SBATCH -n 8
#SBATCH --gres=gpu:a40:2
#SBATCH --mem=128G
#SBATCH -t 00:30:00
#SBATCH -o logs/f180_win_%A.out
#SBATCH -e logs/f180_win_%A.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONPATH="$HOME/DCR/data2vec_main:$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=results/d2v_e1_e3/h4c/fixed180_a995/pretrained_windows
mkdir -p "$OUT" logs
N=2
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=4 $PY scripts/embed_pretrained_windows.py \
    --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
    --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
    --osu-dir data/osu_cache --out-dir "$OUT" \
    --max-windows 24 --device cuda --shard-index $i --num-shards $N \
    --splits train,val,test > "logs/f180_win_shard$i.log" 2>&1 &
done
wait
$PY scripts/merge_window_shards.py --dir "$OUT" --num-shards $N --splits train,val,test
echo "[win] job done $(date)"
