#!/usr/bin/env bash
# Each job runs a single GPU process. Recheck the device before every continuation.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/position
mkdir -p "$out/logs" runs/cnn_p4_sv35/backbone/logs
gpu=$1
shift
[[ $gpu =~ ^[012]$ && $# -gt 0 ]]
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* ]]
if [[ $uuid == GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5 ||
      ( $gpu == 3 && $PWD == /data2/wenhao/DCR_nocap_20261219.CH3aiubc ) ]]; then
    echo "GPU 3 reserved, refusing this queue" >&2
    exit 3
fi
echo "$(date -Iseconds) queued $* $uuid"
exec 9>"runs/cnn_p4_sv35/backbone/logs/$uuid.lock"
flock 9 || exit 3
idle() {
    local apps free util pid name used
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits) || return 1
    while IFS=", " read -r pid name used; do
        [[ -z $pid ]] && continue
        if [[ $name == /usr/bin/sunshine ]] && ((used < 300)); then continue; fi
        return 1
    done <<<"$apps"
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    util=$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu --format=csv,noheader,nounits) || return 1
    ((free >= 12500 && util <= 20))
}
export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
for arch in "$@"; do
    case "$arch" in
        Pre160|Post160) ;;
        *) exit 2 ;;
    esac
    until idle; do
        sleep 30
    done
    echo "$(date -Iseconds) start $arch $uuid"
    nice -n 5 "${DCR_PYTHON:-../DCR/.venv/bin/python}" -Bu scripts/cnn_sv35_position_train.py "$arch"
    echo "$(date -Iseconds) done $arch"
done
