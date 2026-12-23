#!/usr/bin/env bash
# Each worker claims one task at a time. Each stage publishes its own result.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?gpu index}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/raster
mkdir -p "$root/logs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* && -x "$python" ]] || exit 2
exec 9>"$root/logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2

for seed in 0 1 2; do
    for code in 111 100 101 110 000; do
        target="$root/$code/$seed"
        mkdir -p "$target"
        exec 8>"$target/claim.lock"
        if ! flock -n 8 || [[ -s "$target/joint/result.json" ]]; then continue; fi
        IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        if (( free < 11000 || util > 15 )); then
            echo "$(date -Iseconds) GPU $gpu busy, releasing worker"
            exit 0
        fi
        echo "$(date -Iseconds) start $code $seed"
        nice -n 5 "$python" -Bu scripts/cnn_sv35_raster_train.py "$code" "$seed" >> "$target/train.log" 2>&1 || {
            echo "$(date -Iseconds) failed $code $seed"
            exit 1
        }
        echo "$(date -Iseconds) completed $code $seed"
    done
done
echo "$(date -Iseconds) complete"
