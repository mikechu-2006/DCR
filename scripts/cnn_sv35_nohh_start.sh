#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
seed=$1
gpu=${2:-$seed}
[[ $gpu =~ ^[012]$ && $seed =~ ^[012]$ ]]
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5 ]]
export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
out=runs/cnn_p4_sv35/nohh
exec 9>"$out/$seed.lock"
flock -n 9 || exit 2
available() {
    local apps free pid name used
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits) || return 1
    while IFS=", " read -r pid name used; do
        [[ -z $pid ]] && continue
        [[ $name == /usr/bin/sunshine && $used -lt 300 ]] || return 1
    done <<<"$apps"
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
    ((free>=12000))
}
echo "$(date -Iseconds) check $seed $uuid"
until available; do ((SECONDS<7200)) || exit 3; sleep 45; done
echo "$(date -Iseconds) start $seed $uuid"
nice -n 5 ../DCR/.venv/bin/python -Bu scripts/cnn_sv35_nohh_train.py "$seed"
echo "$(date -Iseconds) complete $seed"
