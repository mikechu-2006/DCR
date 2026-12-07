#!/bin/bash
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONPATH="$HOME/DCR:$HOME/DCR/scripts:$HOME/DCR/data2vec_main"
PY="$HOME/.conda/envs/DCR/bin/python"
RUN=$1
CAP=$2
MODE=$3
V2=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/post_v2
PREVIOUS=results/long_chart_uncapped_20261204
ARM="$RUN/cap_$CAP"
DATA=(--manifest data/processed/full_chart_segments.parquet
      --candidate-manifest "$RUN/manifest_$CAP.parquet"
      --split-table data/processed/step1_h4c_fixed180_a995_split.parquet)
EVAL=(--cap "$CAP" --reference "$PREVIOUS/refit_split" --out "$ARM/evaluation")
case "$MODE" in
  fixed)
    "$PY" "$RUN/tools/eval_full_chart_caps.py" "${DATA[@]}" "${EVAL[@]}" \
      --mode fixed --v2-emb "$V2/emb" --tokens "$PREVIOUS/split_tokens" --patch "$ARM/patch"
    ;;
  refit|refit-cpu)
    DEVICE=cuda
    if [[ "$MODE" == refit-cpu ]]; then
      DEVICE=cpu
    fi
    "$PY" "$RUN/tools/fit_full_chart_length_readouts.py" "${DATA[@]}" \
      --v2-emb "$V2/emb" --continuous-emb "$ARM/patch" --token-v2 "$PREVIOUS/split_tokens" \
      --token-continuous "$ARM/patch" --clean-val-ids data/processed/full_chart_val_unseen_ids.txt \
      --policy continuous --token-only --device "$DEVICE" --out "$ARM/refit"
    "$PY" "$RUN/tools/eval_full_chart_caps.py" "${DATA[@]}" "${EVAL[@]}" \
      --mode refit --candidate-refit "$ARM/refit"
    ;;
  compare)
    "$PY" "$RUN/tools/eval_full_chart_caps.py" --mode refit --cap 60 --reference-cap 210 \
      --manifest "$RUN/manifest_210.parquet" --candidate-manifest "$RUN/manifest_60.parquet" \
      --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
      --reference "$RUN/cap_210/refit" --candidate-refit "$RUN/cap_60/refit" \
      --out "$RUN/paired_60_vs_210"
    ;;
  *)
    echo "Unknown mode $MODE" >&2
    exit 2
    ;;
esac
