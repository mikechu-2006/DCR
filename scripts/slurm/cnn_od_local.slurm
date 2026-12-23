#!/usr/bin/env bash
#SBATCH --job-name=rf15-localod
#SBATCH --partition=emergency_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --gres=gpu:a800:1
#SBATCH --time=00:15:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
env/bin/python -B scripts/cnn_od_local_train.py --seed "${SLURM_ARRAY_TASK_ID:?}"
