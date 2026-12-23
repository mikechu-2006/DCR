#!/usr/bin/env bash
#SBATCH --job-name=cnn-history
#SBATCH --partition=emergency_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:a800:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${DCR_PYTHON:-$HOME/.conda/envs/DCR211/bin/python}"
out="${DCR_CNN_DIR:-runs/cnn_p4}"
cache="${DCR_CNN_CACHE:-runs/cnn_p4/cache}"
mkdir -p "$out"
echo "$(date -Iseconds) $SLURM_JOB_ID $(hostname) $*"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
test -f "$cache/index.json"
case "${1:?benchmark, check-local, train, pool, pool-array, branches, or test}" in
    check-local)
        "$py" scripts/cnn_history_benchmark.py --cache-dir "$cache" --run-dir "$out" \
              --arms A --warmup 3 --steps 10
        ;;
    benchmark)
        "$py" scripts/cnn_history_benchmark.py --cache-dir "$cache" --run-dir "$out"
        ;;
    pool-array)
        pools=(p2_0.2 p2_0.3 p1_0.01)
        "$py" scripts/cnn_history_pool_train.py --cache-dir "$cache" --run-dir "$out/explore" \
              --seed "${2:?seed}" --pool "${pools[${SLURM_ARRAY_TASK_ID:?requires an array}]}"
        ;;
    pool)
        "$py" scripts/cnn_history_pool_train.py --cache-dir "$cache" --run-dir "$out/explore" \
              --seed "${2:?seed}" --pool "${3:?pool}"
        ;;
    train)
        test -f "$out/benchmark.json"
        "$py" -m dcr.cnn_history_train --cache-dir "$cache" --run-dir "$out" \
              --seed "${2:?seed}" --stage "${3:-all}" --arms "${4:-ABCDE}"
        ;;
    branches)
        test -f "$out/benchmark.json"
        seed="${2:?seed}"
        test -f "$out/$seed/warm/A/final.pt"
        # Keep frozen diagnostics in one process to reuse local features.
        case "${SLURM_ARRAY_TASK_ID:?requires an array}" in
            0) stage=joint; arms=D ;;
            1) stage=joint; arms=E ;;
            2) stage=joint; arms=A ;;
            3) stage=joint; arms=B ;;
            4) stage=joint; arms=C ;;
            5) test "$seed" = 0; stage=frozen; arms=BCDE ;;
            *) exit 2 ;;
        esac
        "$py" -m dcr.cnn_history_train --cache-dir "$cache" --run-dir "$out" \
              --seed "$seed" --stage "$stage" --arms "$arms"
        ;;
    test)
        "$py" scripts/cnn_history_validation.py --run-dir "$out"
        for seed in 0 1 2; do
            "$py" -m dcr.cnn_history_train --cache-dir "$cache" --run-dir "$out" --stage test --seed "$seed"
        done
        "$py" -m dcr.cnn_history_eval --run-dir "$out"
        ;;
    *) exit 2 ;;
esac
echo "Finished $(date -Iseconds)"
