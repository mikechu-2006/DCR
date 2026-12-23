#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu=$1
[[ $gpu =~ ^[012]$ ]]
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5 ]]
export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
out=runs/cnn_p4_sv35/period
mkdir -p "$out/logs"
exec 9>"$out/logs/$uuid.lock"
flock -n 9 || exit 2
idle_device() {
    local apps pid name mem free
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits) || return 1
    while IFS=", " read -r pid name mem; do
        [[ -z $pid ]] && continue
        [[ $name == /usr/bin/sunshine && $mem -lt 300 ]] || return 1
    done <<<"$apps"
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    ((free >= 12000))
}
for arm in B C; do
    folder=$out/$arm/A/$gpu
    mkdir -p "$folder"
    echo "$(date -Iseconds) waiting $arm $gpu"
    until idle_device; do sleep 30; done
    echo "$(date -Iseconds) start $arm $gpu $uuid"
    nice -n 5 ../DCR/.venv/bin/python -Bu scripts/cnn_sv35_period_train.py "$arm" "$gpu" >> "$folder/train.log" 2>&1
    echo "$(date -Iseconds) done $arm $gpu"
done
until idle_device; do sleep 30; done
nice -n 5 ../DCR/.venv/bin/python -Bu scripts/cnn_sv35_period_export.py "$gpu" A B C
echo "$(date -Iseconds) exported $gpu"
