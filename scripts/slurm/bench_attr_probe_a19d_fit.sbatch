#!/bin/bash
#SBATCH -J bench-a19d-fit
#SBATCH -p debug
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 00:28:00
#SBATCH -o slurm_bench_a19d_fit_%j.out
#SBATCH -e slurm_bench_a19d_fit_%j.err
# a19d probe fit + benchmark inference + 4-arm calibration on the debug CPU
# partition (i64m512u was stuck in queue with reason Priority). No encoder
# forward passes: the a19d content tables already exist.
set -eo pipefail
cd "$HOME/DCR"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
PY=$HOME/.conda/envs/DCR/bin/python
OUT=results/benchmark_attr
PRED=$OUT/pred
MODELS=$OUT/models
mkdir -p "$PRED" "$MODELS" "$OUT/train/a19d"
C=data/processed/chart_content_d2v_a19d-all.parquet
CB=data/processed/benchmark_content_a19d.parquet
test -f "$C" || { echo "missing $C"; exit 3; }
test -f "$CB" || { echo "missing $CB"; exit 3; }
echo "[a19d] fit start $(date)"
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
echo "[a19d] infer start $(date)"
$PY scripts/benchmark_infer.py \
  --model "$MODELS/A19D-full.pt" \
  --content "$CB" \
  --signals data/processed/benchmark_signals.parquet \
  --out "$PRED/A19D.parquet"
echo "[a19d] calibrate start $(date)"
$PY scripts/benchmark_calibrate_eval.py \
  --pred-dir "$PRED" \
  --out-dir "$OUT/eval" \
  --runs A0D,A17D,A19D,A20D,RM_L,D2V_L,M1_L \
  --bootstrap 1000
echo "[a19d] DONE $(date)"
