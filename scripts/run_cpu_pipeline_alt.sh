#!/bin/bash
# CPU-only pre-finetune pipeline on the single-node alternate server.
# Run: nohup bash scripts/run_cpu_pipeline_alt.sh > logs/cpu_pipeline.log 2>&1 &
set -euo pipefail
cd /root/autodl-tmp/DCR
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=64
PY=/root/miniconda3/bin/python
CACHE=data/processed/h4c_a20d_core_states
PREFIX=data/processed/h4c_a20d_prefix_states
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
OUT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[pipeline] start $(date '+%F %T') host=$(hostname) nproc=$(nproc)"

if [ ! -f "$OUT/w_e2.npy" ]; then
  echo "[pipeline] E2 $(date '+%F %T')"
  $PY scripts/probe_history_core.py \
    --core-cache "$CACHE" --split-table "$SPLIT" \
    --arms e2 --aggs threshold,mean \
    --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
    --seed 0 --out-dir "$OUT"
else
  echo "[pipeline] E2 exists"
fi

echo "[pipeline] prefix $(date '+%F %T')"
$PY scripts/extract_prefix_states.py \
  --core-cache "$CACHE" \
  --chart-lengths data/processed/h4c_a20d_window_notes.parquet \
  --split-table "$SPLIT" \
  --ckpt results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/pretrain/best.pt \
  --out-dir "$PREFIX" --splits train,val,test --device cpu --dtype fp16

echo "[pipeline] DS $(date '+%F %T')"
$PY scripts/probe_stamina_prefix.py --mode ds \
  --core-cache "$CACHE" --prefix-cache "$PREFIX" --split-table "$SPLIT" \
  --delta 0.035 --lam 1e-3 --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed 0 --out-dir "$OUT/prefix_ds"

echo "[pipeline] S $(date '+%F %T')"
$PY scripts/probe_stamina_prefix.py --mode s \
  --core-cache "$CACHE" --prefix-cache "$PREFIX" --split-table "$SPLIT" \
  --w-d "$OUT/w_e2.npy" \
  --delta 0.035 --lam 1e-3 --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed 0 --out-dir "$OUT/prefix_s"

echo "[pipeline] T0 $(date '+%F %T')"
$PY scripts/fit_tail_head.py \
  --prefix-cache "$PREFIX" --split-table "$SPLIT" \
  --out-dir "$OUT/tail_t0" --fit-pairs 2000000 --lam 1e-3 --max-iter 200

echo "[pipeline] eval $(date '+%F %T')"
$PY scripts/eval_scores_common.py \
  --split-table "$SPLIT" --out "$OUT/eval_ds_s_t0.json" \
  --score DS="$OUT/prefix_ds/x_ds_val.parquet,$OUT/prefix_ds/x_ds_test.parquet" \
  --score S="$OUT/prefix_s/x_s_val.parquet,$OUT/prefix_s/x_s_test.parquet" \
  --score T0="$OUT/tail_t0/x_T0_val.parquet,$OUT/tail_t0/x_T0_test.parquet"
echo "[pipeline] DONE $(date '+%F %T')"
