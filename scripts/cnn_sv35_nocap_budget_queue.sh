#!/usr/bin/env bash
# One process per free GPU. Avoid using the device when an unrelated compute job is running.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
dir=runs/cnn_p4_sv35_nocap/budget
mkdir -p "$dir/logs"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arg in "$@"; do
    [[ $arg =~ ^([0-9]+):([NFLP])$ ]]
    gpu=${BASH_REMATCH[1]}
    arm=${BASH_REMATCH[2]}
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ $uuid == GPU-* ]]
    exec 9>"$dir/logs/$uuid.lock"
    flock -n 9 || { echo "occupied $gpu"; continue; }
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    util=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    if [[ -n $apps ]] || ((mem < 10000 || util > 20)); then
        echo "GPU $gpu not idle, skipped $arm"
        continue
    fi
    CUDA_VISIBLE_DEVICES=$uuid nohup nice -n 5 "${DCR_PYTHON:-../DCR/.venv/bin/python}" -Bu \
        scripts/cnn_sv35_nocap_budget_train.py "$arm" </dev/null >>"$dir/logs/$arm.log" 2>&1 &
    echo "GPU $gpu $arm pid=$!"
done
