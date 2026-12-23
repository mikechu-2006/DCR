#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/threshold50
gpu=$1
seed=$2
[[ $gpu =~ ^[012]$ && $seed =~ ^[012]$ ]]
mkdir -p "$out/logs"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5 ]]
exec 9>"$out/logs/$uuid.lock"
flock -n 9
exec 8>"$out/logs/seed$seed.lock"
flock -n 8
available() {
    local apps free util
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=process_name --format=csv,noheader) || return 1
    while read -r app; do
        case "$app" in
          ""|*/sunshine|*/llama-server|llama-server) ;;
          *) return 1 ;;
        esac
    done <<< "$apps"
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    util=$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu --format=csv,noheader,nounits) || return 1
    ((free >= 9700 && util <= 35))
}
export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
echo "$(date -Iseconds) prepare $seed $uuid"
for arm in Old50 MidB50 Fixed60; do
    [[ ! -s "$out/$arm/V/$seed/verified.json" ]] || continue
    until available; do
        ((SECONDS < 36000)) || exit 5
        sleep 30
    done
    echo "$(date -Iseconds) start $seed $arm $uuid"
    nice -n 10 "${DCR_PYTHON:-../DCR/.venv/bin/python}" -Bu scripts/cnn_sv35_threshold50_train.py "$seed" "$arm" >>"$out/logs/$seed.$arm.log" 2>&1
    test -s "$out/$arm/V/$seed/verified.json"
    echo "$(date -Iseconds) done $seed $arm"
done
