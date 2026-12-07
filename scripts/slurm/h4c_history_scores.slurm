#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J dcr-hist-sc
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/d2v_e1_e3/history_scores_%A.out
#SBATCH -e logs/d2v_e1_e3/history_scores_%A.err
#
# Score-saving rerun for the paired bootstrap (e0 / e2 / e2_shuffle).
set -euo pipefail
cd "$HOME/DCR"
export ARMS=e0,e2,e2_shuffle
export OUT_DIR=results/d2v_e1_e3/h4c/a20d/history_core_scores/s1
bash scripts/slurm/h4c_history_core.slurm
