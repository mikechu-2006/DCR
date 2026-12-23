#!/usr/bin/env bash
#SBATCH --job-name=h60-seeds
#SBATCH --partition=i64m1tga800ue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a800:1
#SBATCH --time=01:45:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
p="${DCR_PYTHON:-$PWD/env/bin/python}"
mode="${1:?mode}"
i="${SLURM_ARRAY_TASK_ID:-0}"
jobs=()
echo "$(date -Iseconds) $(hostname) $mode $i"
for s in 0 1 2; do
    log="logs/${SLURM_JOB_ID}_${mode}_${i}_${s}.log"
    case "$mode" in
        budget) "$p" -B scripts/cnn_sv35_seed_train.py "$s" all >"$log" 2>&1 & ;;
        *) exit 2 ;;
    esac
    jobs+=("$!")
done
rc=0
for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
echo "$(date -Iseconds) status=$rc"
exit "$rc"
