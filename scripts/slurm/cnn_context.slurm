#!/usr/bin/env bash
#SBATCH --job-name=cnn-context
#SBATCH --partition=i64m1tga800u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:a800:1
#SBATCH --array=0-2%3
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out

# From the project root, create logs/ before submitting with
# sbatch scripts/slurm/cnn_context.slurm [warm|frozen|both]
set -euo pipefail
umask 077
cd "${DCR_ROOT:-${SLURM_SUBMIT_DIR:?}}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

seed="${SLURM_ARRAY_TASK_ID:?requires a seed array}"
stage="${1:-both}"
if (( $# > 1 )) || [[ ! "$seed" =~ ^[012]$ || ! "$stage" =~ ^(warm|frozen|both)$ ]]; then
    echo "Expected seed 0, 1, or 2 and one of warm, frozen, both" >&2
    exit 2
fi
py="${DCR_PYTHON:-$HOME/.conda/envs/DCR211/bin/python}"
cache="${DCR_CNN_CACHE:-runs/cnn_p4/cache}"
out="${DCR_CONTEXT_DIR:-${DCR_CNN_DIR:-runs/cnn_p4/context}}"
test -x "$py"
test -r "$cache/index.json"
mkdir -p "$out"
common=(--seed "$seed" --device cuda --cache-dir "$cache" --run-dir "$out")
echo "$(date -Iseconds) $(hostname) seed=$seed stage=$stage cache=$cache out=$out"

if [[ "$stage" == warm || "$stage" == both ]]; then
    "$py" -B -m dcr.cnn_history_train --stage warm --arms A "${common[@]}"
fi
if [[ "$stage" == frozen || "$stage" == both ]]; then
    test -r "$out/$seed/warm/A/final.pt"
    "$py" -B scripts/cnn_context_train.py "${common[@]}"
fi
echo "Finished $(date -Iseconds)"
