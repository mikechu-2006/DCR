#!/bin/bash
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$HOME/DCR:$HOME/DCR/scripts:$HOME/DCR/data2vec_main"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
PY="$HOME/.conda/envs/DCR/bin/python"
RUN=$1
MODE=$2
V2=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/post_v2
INPUTS=(--v2-emb "$V2/emb" --continuous-emb "$RUN/patch"
        --manifest data/processed/full_chart_segments.parquet
        --split-table data/processed/step1_h4c_fixed180_a995_split.parquet)

case "$MODE" in
  fixed)
    "$PY" "$RUN/tools/eval_full_chart_length.py" "${INPUTS[@]}" \
      --v2-head "$V2/probe/judgement-bt" --out "$RUN/evaluation"
    ;;
  refit|refit-basic)
    POLICY=$3
    OUT="$RUN/refit_$POLICY"
    EXTRA=()
    if [[ "$MODE" == refit-basic ]]; then
      OUT="$RUN/basic_$POLICY"
      EXTRA=(--skip-token --device cpu)
    fi
    "$PY" "$RUN/tools/fit_full_chart_length_readouts.py" "${INPUTS[@]}" \
      --token-v2 "$RUN/split_tokens" --token-continuous "$RUN/patch" \
      --clean-val-ids data/processed/full_chart_val_unseen_ids.txt \
      --policy "$POLICY" --out "$OUT" "${EXTRA[@]}"
    ;;
  compare)
    "$PY" "$RUN/tools/eval_full_chart_length.py" "${INPUTS[@]}" \
      --v2-head "$V2/probe/judgement-bt" --out "$RUN/evaluation" \
      --compare-refits "$RUN/refit_split" "$RUN/refit_continuous"
    ;;
  *)
    echo "Unknown mode $MODE" >&2
    exit 2
    ;;
esac
