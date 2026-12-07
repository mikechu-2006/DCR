#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J dcr-hist-core
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/d2v_e1_e3/history_core_%A.out
#SBATCH -e logs/d2v_e1_e3/history_core_%A.err
#
# E0/E1a/E1b/E2 fit on the 30-token core cache (CPU, full chart scores).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
CACHE=${CORE_CACHE:-data/processed/h4c_a20d_core_states}
MERGE_ROOT=${MERGE_ROOT:-data/processed/h4c_a20d_core_shards}
SPLIT_TABLE=${SPLIT_TABLE:-data/processed/step1_h4c_s1.parquet}
MERGE_NUM=${NUM_SHARDS:-9}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/history_core/s1}
ARMS=${ARMS:-e0,e1a,e1a_shuffle,e2,e2_shuffle}
FITPAIRS=${FIT_PAIRS:-2000000}
MAXOUTER=${MAX_OUTER:-6}
POLISH=${POLISH:-20}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[hist] host=$(hostname) job=$SLURM_JOB_ID cache=$CACHE out=$OUT arms=$ARMS start=$(date +%H:%M:%S)"
$PY scripts/merge_core_shards.py --root "$MERGE_ROOT" --num-shards "$MERGE_NUM" --out "$CACHE"
$PY scripts/probe_history_core.py \
  --core-cache "$CACHE" \
  --split-table "$SPLIT_TABLE" \
  --arms "$ARMS" --aggs mean,threshold \
  --fit-pairs "$FITPAIRS" --max-outer "$MAXOUTER" --polish-steps "$POLISH" \
  --seed 0 --out-dir "$OUT"
echo "[hist] DONE job=$SLURM_JOB_ID $(date +%H:%M:%S)"