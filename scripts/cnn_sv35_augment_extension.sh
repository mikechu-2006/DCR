#!/usr/bin/env bash
# One stage per invocation. Every worker claims one idle GPU and one seed.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
target="${1:?target 50, 70 or 90}"
[[ "$target" =~ ^(50|70|90)$ ]] || exit 2
root=runs/cnn_p4_sv35/equiv/extension
mkdir -p "$root/logs"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-/data/wenhao/DCR/.venv/bin/python}"
[[ -x "$python" ]] || exit 2
if (( $# == 3 )); then
    gpu="$2"
    seed="$3"
    [[ "$gpu" =~ ^[0-9]+$ && "$seed" =~ ^[012]$ ]] || exit 2
    folder="$root/$target/$seed"
    mkdir -p "$folder"
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ "$uuid" == GPU-* ]] || exit 2
    exec 9>"$root/logs/$uuid.lock"
    flock -n 9 || exit 2
    [[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || exit 3
    (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) >= 16000 )) || exit 3
    (( $(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits) <= 20 )) || exit 3
    export CUDA_VISIBLE_DEVICES="$uuid"
    echo "$(date -Iseconds) starting HA $seed $target GPU $gpu"
    nice -n 5 "$python" -Bu scripts/cnn_sv35_augment_extension.py "$seed" "$target" >> "$folder/train.log" 2>&1
    echo "$(date -Iseconds) complete HA $seed $target"
    exit 0
fi
[[ $# == 1 ]] || exit 2
mapfile -t cards < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
for seed in 0 1 2; do
    path="$root/$target/$seed"
    if [[ -s "$path/result.json" ]]; then continue; fi
    if [[ -f "$path/job.lock" ]] && ! flock -n "$path/job.lock" true; then continue; fi
    started=0
    for i in "${!cards[@]}"; do
        gpu=${cards[$i]}
        unset 'cards[i]'
        if [[ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then continue; fi
        if (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 16000 )); then continue; fi
        if (( $(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits) > 20 )); then continue; fi
        nohup bash scripts/cnn_sv35_augment_extension.sh "$target" "$gpu" "$seed" </dev/null >> "$root/logs/${target}_$seed.log" 2>&1 &
        echo "HA $target seed=$seed GPU=$gpu worker=$!"
        started=1
        break
    done
    if (( ! started )); then echo "Pending HA $target seed=$seed"; fi
done
