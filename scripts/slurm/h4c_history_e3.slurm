#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J dcr-hist-e3
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/d2v_e1_e3/history_e3_%A.out
#SBATCH -e logs/d2v_e1_e3/history_e3_%A.err
#
# E3: s refreshed from the current d at every outer round, compared with E0/E2.
set -euo pipefail
cd "$HOME/DCR"
export ARMS=e0,e2,e3
export OUT_DIR=results/d2v_e1_e3/h4c/a20d/history_core_e3/s1
bash scripts/slurm/h4c_history_core.slurm
