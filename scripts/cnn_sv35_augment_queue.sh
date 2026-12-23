#!/usr/bin/env bash
# One extra worker at most per GPU. Co-locate only with this run's own jobs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?gpu index}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/equiv
mkdir -p "$root/logs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-/data/wenhao/DCR/.venv/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* && -x "$python" ]] || exit 2
exec 9>"$root/logs/$CUDA_VISIBLE_DEVICES-aug.lock"
flock -n 9 || exit 2
for seed in 0 1 2; do
    for code in HA MA; do
        target="$root/$code/$seed"
        mkdir -p "$target"
        exec 8>"$target/claim.lock"
        if ! flock -n 8 || [[ -s "$target/joint/result.json" ]]; then continue; fi
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( free < 13500 )); then echo "Insufficient free memory on GPU $gpu"; exit 0; fi
        for pid in $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits); do
            if [[ "$(readlink "/proc/$pid/cwd" || true)" != "$PWD" ]]; then
                echo "GPU $gpu in use outside this study, releasing worker"
                exit 0
            fi
        done
        echo "$(date -Iseconds) start $code $seed"
        nice -n 5 "$python" -Bu scripts/cnn_sv35_augment_train.py "$code" "$seed" >> "$target/train.log" 2>&1 || {
            echo "$(date -Iseconds) failed $code $seed"
            exit 1
        }
        echo "$(date -Iseconds) completed $code $seed"
    done
done
echo "$(date -Iseconds) complete"
