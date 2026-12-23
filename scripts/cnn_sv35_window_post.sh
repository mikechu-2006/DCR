#!/usr/bin/env bash
# Follow the training queue on a released GPU. No additional optimizer steps.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35/window
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
exec 8>"$root/post.lock"
flock -n 8 || exit 2
echo "$(date -Iseconds) waiting for training"
for i in {1..600}; do
    if grep -qE '(failed | unavailable$)' "$root"/logs/worker*.log; then exit 1; fi
    if [[ $(find "$root" -mindepth 3 -maxdepth 3 -name test_meta.json | wc -l) -eq 6 ]]; then
        for gpu in "$@"; do
            [[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
            CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
            export CUDA_VISIBLE_DEVICES
            [[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
            exec 9>"$root/logs/$CUDA_VISIBLE_DEVICES.lock"
            if ! flock -n 9; then continue; fi
            stats=$(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
            IFS=', ' read -r free util <<< "$stats"
            if (( free >= 11000 && util <= 15 )); then
                echo "$(date -Iseconds) GPU $gpu starting benchmark"
                if [[ ! -s "$root/bench.json" ]]; then
                    nice -n 5 "$python" -B scripts/cnn_sv35_bench.py
                fi
                echo "$(date -Iseconds) GPU $gpu validation masks"
                nice -n 5 "$python" -B scripts/cnn_sv35_window_swap.py
                echo "$(date -Iseconds) post complete"
                exit 0
            fi
            exec 9>&-
        done
    fi
    sleep 20
done
echo "$(date -Iseconds) unavailable"
exit 1
