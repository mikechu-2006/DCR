#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J dcr-cont-ms
#SBATCH -c 1
#SBATCH --mem=12G
#SBATCH -t 10:00:00
#SBATCH --array=0-24
#SBATCH -o logs/d2v_e1_e3/cont_ms_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/cont_ms_%A_%a.err
#
# Multi-seed continuous-loss experiment: 5 arms x 5 seeds = 25 independent
# 1-CPU array tasks.  Arms: b0/t0 mean, b2/t2/t2h threshold.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ARMS=(b0 t0 b2 t2 t2h)
SEEDS=(0 1 2 3 4)
i=${SLURM_ARRAY_TASK_ID}
arm=${ARMS[$((i % 5))]}
seed=${SEEDS[$((i / 5))]}
OUT=results/continuous_loss/ms/${arm}_s${seed}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[cont-ms] host=$(hostname) job=${SLURM_JOB_ID} task=$i arm=$arm seed=$seed start=$(date +%F' '%T)"
$PY scripts/probe_continuous_loss.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --arms "$arm" --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed "$seed" --out-dir "$OUT"
echo "[cont-ms] DONE job=${SLURM_JOB_ID} task=$i arm=$arm seed=$seed end=$(date +%F' '%T)"
