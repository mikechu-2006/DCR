#!/bin/bash
# Fit the frozen readout matrix for E1a seeds 1/2 at one epoch tag (single CPU node).
# Env: EPOCH=ep05|ep03, THREADS (default 48).
set -eo pipefail
cd "$HOME/DCR"
R=results/s512l_attention_radius_20261205
PY="$HOME/.conda/envs/DCR211/bin/python"
EPOCH="$EPOCH"
THREADS="$THREADS"; [ -z "$THREADS" ] && THREADS=48
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
mkdir -p "$R/matrix_in" "$R/matrix" "$R/logs"
for s in 1 2; do
  mkdir -p "$R/matrix_in/s$s"
  for r in l128 l512; do
    ln -sfn "$PWD/$R/emb/$r/s$s" "$R/matrix_in/s$s/$r"
  done
done
echo "[matrix] host=$(hostname) epoch=$EPOCH threads=$THREADS start=$(date +%Y-%m-%d_%H:%M:%S)"
for s in 1 2; do
  MLOG="$R/logs/matrix_s$s-$EPOCH.log"
  echo "[matrix] seed=$s epoch=$EPOCH start=$(date +%H:%M:%S)"
  $PY scripts/fit_radius_readout_matrix.py \
    --emb-root "$R/matrix_in/s$s" --radii l128,l512 --epochs "$EPOCH" \
    --out-dir "$R/matrix/s$s" --threads "$THREADS" --device cpu \
    --arms A,B,BD3,BD3z --seeds 0,1,2 \
    2>&1 | tee "$MLOG"
done
echo "[matrix] DONE epoch=$EPOCH $(date +%Y-%m-%d_%H:%M:%S)"
