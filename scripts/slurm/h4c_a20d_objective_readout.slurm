#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-objabl-readout
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/abl_readout_%A_%a.out
#SBATCH -e logs/abl_readout_%A_%a.err
#
# Frozen-feature readout for the RECON / D2V backbones (+ the shared random init
# as a reference).  No fine-tuning, no test metrics: encode train+val windows,
# pool to chart vectors, fit one L2 linear BT head per arm on the same train
# pairs, and write d_val for the paired evaluator.
#
#   array 0 = recon, 1 = d2v, 2 = random-init reference
#   train.parquet is reused when present (a previous 30-min debug job already
#   encoded it); only the missing splits are recomputed.
set -euo pipefail
cd "$HOME/abl/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$PWD/data2vec_main"
PY="${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}"
OUT="${OUT:-$HOME/abl/runs/a20d_objective_ablation/h4c_s1}"
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) ARM=recon ;;
  1) ARM=d2v ;;
  2) ARM=random ;;
  *) echo "bad array task"; exit 2 ;;
esac
case "$ARM" in
  recon) BB="$OUT/pretrain/recon/seed0/backbone.pt" ;;
  d2v)   BB="$OUT/pretrain/data2vec/seed0/backbone.pt" ;;
  random) BB="$OUT/prep/init/seed0.pt" ;;
esac
CACHE="$OUT/probe/$ARM/window_vectors"
LIN="$OUT/probe/$ARM/linear"
mkdir -p "$CACHE" "$LIN" logs
SPLITS="train,val"
if [ -f "$CACHE/train.parquet" ]; then SPLITS="val"; fi
echo "[$(date +%H:%M:%S)] host=$(hostname) arm=$ARM backbone=$BB splits=$SPLITS start"
"$PY" scripts/precompute_window_vectors.py \
  --init-backbone "$BB" \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --osu-dir data/osu_cache --splits "$SPLITS" \
  --max-windows 24 --batch-charts 16 --device cuda \
  --log-every 2000 --out-dir "$CACHE"
echo "[$(date +%H:%M:%S)] precompute DONE; fitting linear head"
"$PY" scripts/probe_frozen_window_vectors.py \
  --window-cache "$CACHE" \
  --split-table data/processed/step1_h4c_s1.parquet \
  --pool meanl2 --fit-pairs 2000000 --lam 1e-3 --device cpu \
  --out-dir "$LIN"
S="$OUT/ft_score/$ARM/seed0/probe"
mkdir -p "$S"
cp "$LIN/d_meanl2_val.parquet" "$S/d_val.parquet"
echo "[$(date +%H:%M:%S)] arm=$ARM READOUT_DONE"
ls -l "$S"
