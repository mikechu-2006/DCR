#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-core-pretrain
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/d2v_e1_e3/core_pretrain_%A.out
#SBATCH -e logs/d2v_e1_e3/core_pretrain_%A.err
#
# Same-input masked-core pretraining for the 512-d / 12-layer upper Transformer.
# 40 epochs = ~4.2k optimizer steps at 128 segments/step.  The curve and
# ep010/020/030/040 checkpoints are kept to decide whether 40 epochs converged.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/pretrain}
EPOCHS=${EPOCHS:-40}
mkdir -p "$OUT" logs/d2v_e1_e3
RESUME=""
if [ -f "$OUT/last.pt" ]; then RESUME="--resume $OUT/last.pt"; fi
echo "[core-pretrain] host=$(hostname) job=$SLURM_JOB_ID out=$OUT epochs=$EPOCHS resume=$RESUME start=$(date +%F' '%T)"
$PY scripts/pretrain_core_readout.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --chart-lengths data/processed/h4c_a20d_window_notes.parquet \
  --split-table data/processed/step1_h4c_s1.parquet \
  --out-dir "$OUT" \
  --epochs "$EPOCHS" --batch-segments 128 \
  --dim 512 --layers 12 --heads 8 --ff-mult 4 \
  --lr 2e-4 --weight-decay 0.01 --warmup-frac 0.05 \
  --ratio 0.20 --spans 1,2,4 \
  --val-mod 20 --val-segments 256 \
  --save-every 10 --log-every 50 \
  --device cuda --bf16 $RESUME
echo "[core-pretrain] DONE job=$SLURM_JOB_ID $(date +%F' '%T)"
