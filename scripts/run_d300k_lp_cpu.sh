#!/bin/bash
# A on the 96-core CPU host: D300k per-window features + Lp p=8 BT/Gauss.
set -uo pipefail
REPO=/data/wenhao/DCR
cd "$REPO" || exit 1
PY="$REPO/.venv/bin/python"
SPLIT="$REPO/data/processed/step1_h4c_fixed180_a995_split.parquet"
D_CKPT="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt"
WIN="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/d300k_win"
OUT="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/d300k_lp"
RES="$REPO/results/unified/fixed180_a995_s1/d300k_lp"
mkdir -p "$WIN" "$OUT" "$RES" logs

echo "[cpu-a] start $(date) host=$(hostname)"
$PY - <<'PY'
import torch
torch.set_num_threads(10)
print("[cpu-a] torch", torch.__version__, "threads", torch.get_num_threads())
PY
sha256sum "$D_CKPT"

# four shards, 10 threads each = 40 cores, below half of 96
pids=()
for s in 0 1 2 3; do
  echo "[cpu-a] shard $s"
  ( export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10
    nice -n 10 "$PY" scripts/embed_pretrained_windows.py \
      --ckpt "$D_CKPT" --out-dir "$WIN" --split-table "$SPLIT" \
      --osu-dir "$REPO/data/osu_cache" --max-windows 24 --batch-charts 4 \
      --device cpu --num-shards 4 --shard-index "$s" \
      > "logs/d300k_extract_shard${s}.log" 2>&1 ) &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if [ "$fail" -ne 0 ]; then
  echo "[cpu-a] extraction failed" >&2
  tail -40 logs/d300k_extract_shard*.log >&2
  exit 1
fi

echo "[cpu-a] merge shards"
"$PY" scripts/merge_window_shards.py --dir "$WIN" --num-shards 4 || exit 1

echo "[cpu-a] p=1 BT init"
"$PY" scripts/fit_lp_probe.py --win-dir "$WIN" --split-table "$SPLIT" \
  --out-dir "$OUT/p1_bt" --power 1 --loss bt --lam 1e-3 --maxiter 200 \
  --threads 8 --device cpu || exit 1

for loss in bt gauss; do
  echo "[cpu-a] p=8 $loss"
  "$PY" scripts/fit_lp_probe.py --win-dir "$WIN" --split-table "$SPLIT" \
    --out-dir "$OUT/p8_${loss}" --power 8 --loss "$loss" --lam 1e-3 \
    --init-w "$OUT/p1_bt/fit.json" --maxiter 120 --threads 8 --device cpu || exit 1
done

for arm in p8_bt p8_gauss; do
  echo "[cpu-a] ext5 $arm"
  "$PY" scripts/eval_d_ext5_fixed180.py --split-table "$SPLIT" \
    --d-val "$OUT/$arm/d_val.parquet" --d-test "$OUT/$arm/d_test.parquet" \
    --out-dir "$RES/${arm}_ext5" --bootstrap-reps 600 || exit 1
done

touch "$OUT/DONE"
echo "[cpu-a] done $(date)"