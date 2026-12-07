#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J radius_extract0
#SBATCH -N1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o logs/radius_extract0_%j.out
#SBATCH -e logs/radius_extract0_%j.err
set -eo pipefail
cd "$HOME/DCR"
echo "[slurm] job=$SLURM_JOB_ID node=$(hostname) start=$(date +%Y-%m-%d_%H:%M:%S)"
bash results/s512l_attention_radius_20261205/run_seed0_ep03_extract.sh
echo "[slurm] end=$(date +%Y-%m-%d_%H:%M:%S)"
