#!/usr/bin/env bash
#SBATCH --job-name=cnn-g-summary
#SBATCH --partition=i64m512u
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 0 1 2; do
    test -s "runs/cnn_p4/context_fixed/$seed/context_complete.json"
done
"${DCR_PYTHON:-$PWD/env/bin/python}" -B scripts/cnn_context_fixed_summary.py \
    --val-features runs/cnn_p4/staging_074/val_features.csv
