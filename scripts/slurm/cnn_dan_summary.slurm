#!/usr/bin/env bash
#SBATCH --job-name=cnn-dan04-sum
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"${DCR_PYTHON:-$PWD/env/bin/python}" -B scripts/cnn_dan_summary.py
