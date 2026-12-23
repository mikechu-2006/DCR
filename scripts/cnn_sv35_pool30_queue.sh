#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu=$1
[[ "$gpu" =~ ^[012]$ ]] || exit 3
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5 ]] || exit 3
out=runs/cnn_p4_sv35/pool30
mkdir -p "$out/logs"
exec 9>"$out/logs/$uuid.lock"
flock -n 9 || exit 2
export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
available() {
    local pid name mem free apps own=0
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits) || return 1
    while IFS=", " read -r pid name mem; do
        [[ -z $pid ]] && continue
        if [[ $name == /usr/bin/sunshine ]] && ((mem < 300)); then continue; fi
        [[ "$(readlink "/proc/$pid/cwd" || true)" == "$PWD" ]] || return 1
        grep -Fq 'scripts/cnn_sv35_backbone_train.py' "/proc/$pid/cmdline" || return 1
        own=$((own+1))
    done <<<"$apps"
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    ((own <= 1 && free >= 10300))
}
for arm in A B C D; do
    folder=$out/$arm/A/$gpu
    [[ -s "$folder/joint/result.json" ]] && continue
    mkdir -p "$folder"
    echo "$(date -Iseconds) waiting $gpu $arm"
    until available; do sleep 45; done
    echo "$(date -Iseconds) start $gpu $arm $uuid"
    nice -n 5 ../DCR/.venv/bin/python -Bu scripts/cnn_sv35_pool30_train.py "$arm" "$gpu" >> "$folder/train.log" 2>&1
    echo "$(date -Iseconds) done $gpu $arm"
done
