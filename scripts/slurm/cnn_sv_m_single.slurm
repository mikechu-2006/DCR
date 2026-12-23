#!/usr/bin/env bash
#SBATCH --job-name=sv-m-all
#SBATCH --partition=emergency_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a800:1
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
jobs=()
for seed in 0 1 2; do
    SLURM_ARRAY_TASK_ID=$seed bash scripts/slurm/cnn_sv_m.slurm >"logs/sv-m-${SLURM_JOB_ID}_$seed.out" 2>&1 &
    jobs+=("$!")
done
rc=0
for pid in "${jobs[@]}"; do
    wait "$pid" || rc=1
done
exit "$rc"
