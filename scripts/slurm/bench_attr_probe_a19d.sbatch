#!/bin/bash
#SBATCH -J bench-attr-a19d
#SBATCH -p i64m512u
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o slurm_bench_a19d_%j.out
#SBATCH -e slurm_bench_a19d_%j.err
# Add A19D (a20d minus kiai, 19ch) to the VSRG benchmark ablation without
# retraining any encoder: fit its randommerge linear_extra, infer benchmark
# predictions, then rerun the shared 5-fold isotonic calibration over 4 arms.
set -eo pipefail
cd "$HOME/DCR"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
PY=$HOME/.conda/envs/DCR/bin/python
OUT=results/benchmark_attr
PRED=$OUT/pred
MODELS=$OUT/models
mkdir -p "$PRED" "$MODELS"
for ref in RM_L D2V_L M1_L; do
  if [ -f "results/benchmark_ref/$ref.parquet" ]; then
    cp -f "results/benchmark_ref/$ref.parquet" "$PRED/$ref.parquet"
  fi
done
C=data/processed/chart_content_d2v_a19d-all.parquet
CB=data/processed/benchmark_content_a19d.parquet
test -f "$C" || { echo "missing $C"; exit 3; }
test -f "$CB" || { echo "missing $CB"; exit 3; }
echo "[a19d] fit $(date)"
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
echo "[a19d] infer $(date)"
$PY scripts/benchmark_infer.py \
  --model "$MODELS/A19D-full.pt" \
  --content "$CB" \
  --signals data/processed/benchmark_signals.parquet \
  --out "$PRED/A19D.parquet"
echo "[a19d] calibrate 4 arms $(date)"
$PY scripts/benchmark_calibrate_eval.py \
  --pred-dir "$PRED" \
  --out-dir "$OUT/eval" \
  --runs A0D,A17D,A19D,A20D,RM_L,D2V_L,M1_L \
  --bootstrap 1000
echo "[a19d] DONE $(date)"
