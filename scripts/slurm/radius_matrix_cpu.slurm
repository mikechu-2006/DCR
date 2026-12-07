#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J radius_matrix
#SBATCH -N1
#SBATCH -n1
#SBATCH -c 48
#SBATCH --mem=180G
#SBATCH -t 3:00:00
#SBATCH -o logs/radius_matrix_%j.out
#SBATCH -e logs/radius_matrix_%j.err
set -eo pipefail
cd "$HOME/DCR"
echo "[slurm] job=$SLURM_JOB_ID epoch=$EPOCH node=$(hostname) start=$(date +%Y-%m-%d_%H:%M:%S)"
bash results/s512l_attention_radius_20261205/run_matrix_seed.sh
echo "[slurm] end=$(date +%Y-%m-%d_%H:%M:%S)"
