#!/usr/bin/env bash
#SBATCH --job-name=cnn-input
#SBATCH --partition=i64m1tga800ue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:a800:1
#SBATCH --array=0-2%3
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
seed="${SLURM_ARRAY_TASK_ID:?}"
[[ "$seed" =~ ^[0-2]$ ]] || exit 2
# Each seed runs the complete matrix defined by dcr.cnn_input.ARMS.
echo "$(date -Iseconds) $(hostname) seed=$seed"
"${DCR_PYTHON:-$PWD/env/bin/python}" -B scripts/cnn_input_train.py --seed "$seed"
