#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-core-sh
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --array=0-8
#SBATCH -o logs/d2v_e1_e3/core_shard_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/core_shard_%A_%a.err
#
# Sharded CPU extraction of the short-view core cache (GPU queues are saturated).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT_ROOT=${OUT_ROOT:-data/processed/h4c_a20d_core_shards}
NUM=${NUM_SHARDS:-9}
SHARD=${SLURM_ARRAY_TASK_ID}
CKPT=runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt
mkdir -p "$OUT_ROOT/shard_$SHARD" logs/d2v_e1_e3
echo "[core-sh] host=$(hostname) job=$SLURM_JOB_ID shard=$SHARD/$NUM start=$(date +%H:%M:%S)"
$PY scripts/extract_core_states.py \
  --ckpt "$CKPT" --config data2vec_main/configs/audio_style_a20_b.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --splits train,val,test --out-dir "$OUT_ROOT/shard_$SHARD" \
  --shard "$SHARD" --num-shards "$NUM" \
  --device cpu --batch-blocks 512 --log-every 200
echo "[core-sh] DONE shard=$SHARD $(date +%H:%M:%S)"
