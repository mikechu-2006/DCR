#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J radius_seed
#SBATCH -N1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 5:00:00
#SBATCH -o logs/radius_seed_%j.out
#SBATCH -e logs/radius_seed_%j.err
#
# One (ROLE, SEED) arm of the paired S512-L radius replication.
# Submit with:  sbatch --export=ALL,ROLE=l128,SEED=1 scripts/slurm/radius_seed.slurm
set -eo pipefail
cd "$HOME/DCR"
echo "[slurm] job=$SLURM_JOB_ID role=$ROLE seed=$SEED node=$(hostname) start=$(date +%Y-%m-%d_%H:%M:%S)"
bash results/s512l_attention_radius_20261205/run_gpu_seed.sh
echo "[slurm] end=$(date +%Y-%m-%d_%H:%M:%S)"
