#!/usr/bin/env bash
# One worker per available GPU. Jobs own disjoint file locks across workers.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/window
logs="$root/logs"
mkdir -p "$logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
exec >>"$logs/worker_$gpu.log" 2>&1
log() { echo "$(date -Iseconds) GPU $gpu $*"; }
log "started"
for spec in 0_replay 1_replay 2_replay 0_H120 0_H16 1_H120 1_H16 2_H120 2_H16; do
    seed=${spec%_*}
    arm=${spec#*_}
    out="$root/$seed/$arm/test_meta.json"
    if [[ "$arm" == replay ]]; then out="$root/$seed/$arm/replay.json"; fi
    [[ -s "$out" ]] && continue
    exec 8>"$logs/$spec.lock"
    if ! flock -n 8; then continue; fi
    if [[ -s "$out" ]]; then continue; fi
    for i in {1..120}; do
        stats=$(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        IFS=', ' read -r free util <<< "$stats"
        if (( free >= 11000 && util <= 15 )); then break; fi
        if (( i == 120 )); then log "unavailable"; exit 1; fi
        sleep 30
    done
    log "start $spec"
    nice -n 5 "$python" -B scripts/cnn_sv35_window.py --seed "$seed" --arm "$arm" >>"$logs/$spec.log" 2>&1 || {
        log "failed $spec"
        exit 1
    }
    test -s "$out"
    log "finished $spec"
done
log "worker finished"
