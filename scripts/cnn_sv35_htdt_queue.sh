#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu=$1
shift
[[ $gpu =~ ^[012]$ && $# -ge 1 ]]
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5 ]]
out=runs/cnn_p4_sv35/htdt/logs
mkdir -p "$out"
exec 9>"$out/$uuid.lock"
flock -w 14400 9
export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
idle_gpu() {
    local apps free util
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ -z $apps ]] || return 1
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    util=$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu --format=csv,noheader,nounits) || return 1
    ((free >= 12000 && util <= 20))
}
for task in "$@"; do
    [[ $task =~ ^([ABX])([012])$ ]]
    seed=${task:1}
    case ${task:0:1} in
        A) cmd=(scripts/cnn_sv35_pool30_train.py A "$seed");;
        B) cmd=(scripts/cnn_sv35_htdt_train.py "$seed");;
        X) cmd=(scripts/cnn_sv35_htdt_export.py "$seed");;
    esac
    until idle_gpu; do sleep 30; done
    echo "$(date -Iseconds) start $task $uuid"
    nice -n 5 "${DCR_PYTHON:-../DCR/.venv/bin/python}" -Bu "${cmd[@]}" >>"$out/$task.log" 2>&1
    echo "$(date -Iseconds) done $task"
done
