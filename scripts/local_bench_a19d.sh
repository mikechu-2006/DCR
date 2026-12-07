#!/bin/bash
# Local (8-core) a19d probe fit + benchmark inference + 4-arm isotonic calibration.
# HPC i64m512u queued (priority) and debug hit MaxJobsPerAccount; the a19d
# content tables already exist, so this is CPU-only (no encoder forward).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/benchmark_attr
PRED=$OUT/pred
MODELS=$OUT/models
mkdir -p "$PRED" "$MODELS" "$OUT/train/a19d"
PY=python3
C=data/processed/chart_content_d2v_a19d-all.parquet
CB=data/processed/benchmark_content_a19d.parquet
echo "[local-a19d] fit $(date)"
$PY scripts/step2_cm3p_rank.py \
  --in data/processed/step1_randommerge_pairbest_content.parquet \
  --content-path "$C" \
  --signal-table data/processed/rank_signals_1k.parquet \
  --extra-signals msd_overall,sunny_star \
  --model linear_extra --lam 1e-3 --val-frac 0 --seed 0 --threads 8 \
  --name cm3p_linear_extra --fit-all \
  --save-model "$MODELS/A19D-full.pt" \
  --out-signals "$OUT/train/a19d/signals.parquet" \
  --out-json "$OUT/train/a19d/train.json"
echo "[local-a19d] infer $(date)"
$PY scripts/benchmark_infer.py \
  --model "$MODELS/A19D-full.pt" \
  --content "$CB" \
  --signals data/processed/benchmark_signals.parquet \
  --out "$PRED/A19D.parquet"
echo "[local-a19d] calibrate 4 arms $(date)"
$PY scripts/benchmark_calibrate_eval.py \
  --pred-dir "$PRED" \
  --out-dir "$OUT/eval" \
  --runs A0D,A17D,A19D,A20D,RM_L,D2V_L,M1_L \
  --bootstrap 1000
{
  echo "# a19d added to VSRG benchmark ablation (local 8-core) — $(date)"
  echo
  echo "## eval summary (isotonic + linear rows)"
  if [ -f "$OUT/eval/summary.csv" ]; then echo '~~~'; cat "$OUT/eval/summary.csv"; echo '~~~'; fi
  echo
  echo "## per-family (isotonic)"
  $PY - <<'PY'
import pandas as pd
pg = pd.read_csv('results/benchmark_attr/eval/per_group.csv')
tb = pg[pg['group']=='family'].pivot_table(index='value', columns='run', values='mae')
cols = [c for c in ['A0D','A17D','A19D','A20D','RM_L','D2V_L'] if c in tb.columns]
print(tb[cols].round(4).to_string())
PY
} > "$OUT/STATUS_BENCH_A19D.md"
echo "[local-a19d] DONE $(date)"
