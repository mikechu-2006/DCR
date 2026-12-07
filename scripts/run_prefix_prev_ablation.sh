#!/bin/bash
# Ablation: s sees [0,i-1] instead of [0,i].
#   z_i := U([0,i-1])  (state after core i-1; first cores have no history -> 0)
# Same fixed d (w_e2), same pairs, same fitter as the S arm.
set -euo pipefail
cd /root/DCR
PY=/root/miniconda3/bin/python
CACHE=data/processed/h4c_a20d_core_states
P1=data/processed/h4c_a20d_prefix_states_prev
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
OUT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1
DEV=${1:-cpu}
mkdir -p "$OUT"

if [ ! -f "$P1/test/h.bin" ]; then
  echo "[prev] extract shift=1 device=$DEV $(date '+%F %T')"
  $PY scripts/extract_prefix_states.py \
    --core-cache "$CACHE" \
    --chart-lengths data/processed/h4c_a20d_window_notes.parquet \
    --split-table "$SPLIT" \
    --ckpt results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/pretrain/best.pt \
    --out-dir "$P1" --splits train,val,test --device "$DEV" --dtype fp16 --shift 1
else
  echo "[prev] prefix cache exists"
fi

echo "[prev] fit S_prev $(date '+%F %T')"
$PY scripts/probe_stamina_prefix.py --mode s \
  --core-cache "$CACHE" --prefix-cache "$P1" --split-table "$SPLIT" \
  --w-d "$OUT/w_e2.npy" \
  --delta 0.035 --lam 1e-3 --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed 0 --out-dir "$OUT/prefix_s_prev"

echo "[prev] eval $(date '+%F %T')"
$PY scripts/eval_scores_common.py \
  --split-table "$SPLIT" --out "$OUT/eval_s_prev.json" \
  --score E2="$OUT/x_e2_threshold_val.parquet,$OUT/x_e2_threshold_test.parquet" \
  --score DS="$OUT/prefix_ds/x_ds_val.parquet,$OUT/prefix_ds/x_ds_test.parquet" \
  --score S="$OUT/prefix_s/x_s_val.parquet,$OUT/prefix_s/x_s_test.parquet" \
  --score S_prev="$OUT/prefix_s_prev/x_s_val.parquet,$OUT/prefix_s_prev/x_s_test.parquet"

echo "[prev] paired $(date '+%F %T')"
$PY scripts/paired_bootstrap_scores.py \
  --split-table "$SPLIT" --ref S \
  --score S_prev="$OUT/prefix_s_prev/x_s_val.parquet,$OUT/prefix_s_prev/x_s_test.parquet" \
  --score DS="$OUT/prefix_ds/x_ds_val.parquet,$OUT/prefix_ds/x_ds_test.parquet" \
  --out "$OUT/paired_S_vs_Sprev.json"
echo "[prev] DONE $(date '+%F %T')"
