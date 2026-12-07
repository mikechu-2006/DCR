#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-prefix-cpu
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o logs/d2v_e1_e3/prefix_cpu_%A.out
#SBATCH -e logs/d2v_e1_e3/prefix_cpu_%A.err
#
# CPU-only pre-finetune pipeline:
#   1) E2 head on fixed180_a995 (if missing)
#   2) causal prefix states z_i = U([0,i]) from the frozen pretrained U
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32
PY="${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}"
CACHE="${CORE_CACHE:-data/processed/h4c_a20d_core_states}"
SPLIT="${SPLIT_TABLE:-data/processed/step1_h4c_fixed180_a995_split.parquet}"
OUT="${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1}"
mkdir -p "$OUT" logs/d2v_e1_e3 data/processed
echo "[prefix] host=$(hostname) job=${SLURM_JOB_ID} start=$(date '+%F %T')"

if [ ! -f "$OUT/w_e2.npy" ]; then
  echo "[prefix] fitting E2 head"
  $PY scripts/probe_history_core.py \
    --core-cache "$CACHE" --split-table "$SPLIT" \
    --arms e2 --aggs threshold,mean \
    --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
    --seed 0 --out-dir "$OUT"
else
  echo "[prefix] E2 head exists: $OUT/w_e2.npy"
fi

echo "[prefix] extracting causal prefix states"
$PY scripts/extract_prefix_states.py \
  --core-cache "$CACHE" \
  --chart-lengths data/processed/h4c_a20d_window_notes.parquet \
  --split-table "$SPLIT" \
  --ckpt results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/pretrain/best.pt \
  --out-dir data/processed/h4c_a20d_prefix_states \
  --splits train,val,test --device cpu --dtype fp16
echo "[prefix] DONE job=${SLURM_JOB_ID} $(date '+%F %T')"
