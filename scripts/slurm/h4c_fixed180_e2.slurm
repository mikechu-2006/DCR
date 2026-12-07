#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J dcr-f180-e2
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/d2v_e1_e3/history_f180_%A.out
#SBATCH -e logs/d2v_e1_e3/history_f180_%A.err
#
# E0/E2 on the fixed-180 / 99.5% ACC cohort.
set -euo pipefail
cd "$HOME/DCR"
export ARMS=e0,e2
export SPLIT_TABLE=data/processed/step1_h4c_fixed180_a995_split.parquet
export OUT_DIR=results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1
bash scripts/slurm/h4c_history_core.slurm
