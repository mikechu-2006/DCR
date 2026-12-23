#!/usr/bin/env bash
# One worker per idle GPU. Lock each seed separately to allow resuming either worker.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index required}"
[[ "$gpu" == 0 || "$gpu" == 1 ]] || exit 2
p="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root=runs/cnn_p4/sv_extreme/M_no_sv
mkdir -p "$root/logs"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
exec 9>"$root/logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
for seed in 0 1 2; do
    exec 8>"$root/logs/$seed.lock"
    if ! flock -n 8; then continue; fi
    if [[ -s "$root/$seed/M/result.json" ]]; then continue; fi
    for trial in {1..120}; do
        stats=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        IFS=', ' read -r free util <<< "$stats"
        if (( free >= 10000 && util <= 10 )); then break; fi
        echo "$(date -Iseconds) GPU $gpu waiting for availability"
        if (( trial == 120 )); then exit 1; fi
        sleep 30
    done
    echo "$(date -Iseconds) GPU $gpu starting seed=$seed"
    nice -n 5 "$p" -B scripts/cnn_sv_m_train.py --seed "$seed" >> "$root/logs/$seed.log" 2>&1
    test -s "$root/$seed/M/result.json"
    echo "$(date -Iseconds) GPU $gpu finished seed=$seed"
done
