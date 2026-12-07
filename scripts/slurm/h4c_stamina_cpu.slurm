#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-stamina-cpu
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o logs/d2v_e1_e3/stamina_cpu_%A.out
#SBATCH -e logs/d2v_e1_e3/stamina_cpu_%A.err
#
# CPU-only pre-finetune pipeline, after prefix states exist:
#   DS (no d) + S (d + prefix s) + T0 (frozen-U tail head) + common eval.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16
PY="${DCR_PYTHON:-$HOME/.conda/envs/dcr/bin/python}"
CACHE="${CORE_CACHE:-data/processed/h4c_a20d_core_states}"
PREFIX="${PREFIX_CACHE:-data/processed/h4c_a20d_prefix_states}"
SPLIT="${SPLIT_TABLE:-data/processed/step1_h4c_fixed180_a995_split.parquet}"
OUT="${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1}"
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[stamina] host=$(hostname) job=${SLURM_JOB_ID} start=$(date '+%F %T')"

$PY scripts/probe_stamina_prefix.py --mode ds \
  --core-cache "$CACHE" --prefix-cache "$PREFIX" --split-table "$SPLIT" \
  --delta 0.035 --lam 1e-3 --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed 0 --out-dir "$OUT/prefix_ds"

$PY scripts/probe_stamina_prefix.py --mode s \
  --core-cache "$CACHE" --prefix-cache "$PREFIX" --split-table "$SPLIT" \
  --w-d "$OUT/w_e2.npy" \
  --delta 0.035 --lam 1e-3 --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed 0 --out-dir "$OUT/prefix_s"

$PY scripts/fit_tail_head.py \
  --prefix-cache "$PREFIX" --split-table "$SPLIT" \
  --out-dir "$OUT/tail_t0" --fit-pairs 2000000 --lam 1e-3 --max-iter 200

$PY scripts/eval_scores_common.py \
  --split-table "$SPLIT" --out "$OUT/eval_ds_s_t0.json" \
  --score DS="$OUT/prefix_ds/x_ds_val.parquet,$OUT/prefix_ds/x_ds_test.parquet" \
  --score S="$OUT/prefix_s/x_s_val.parquet,$OUT/prefix_s/x_s_test.parquet" \
  --score T0="$OUT/tail_t0/x_T0_val.parquet,$OUT/tail_t0/x_T0_test.parquet"
echo "[stamina] DONE job=${SLURM_JOB_ID} $(date '+%F %T')"
