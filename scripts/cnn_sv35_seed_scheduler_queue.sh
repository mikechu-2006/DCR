#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/seeds
logs="$root/logs"
mkdir -p "$logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$PWD/env/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$logs/$CUDA_VISIBLE_DEVICES.lock"
flock -w 11000 9 || exit 2
exec >>"$logs/scheduler_gpu$gpu.log" 2>&1
log() { echo "$(date -Iseconds) GPU $gpu $*"; }
log "worker started"
tasks=({0,1,2}/plateau {0,1,2}/cosine {0,1,2}/delayed)
while true; do
    chosen=()
    for task in "${tasks[@]}"; do
        [[ -s "$root/scheduler/$task/result.json" ]] && continue
        if (( ${#chosen[@]}==0 )); then fd=7; exec 7>"$logs/scheduler_${task//\//_}.lock"
        else fd=8; exec 8>"$logs/scheduler_${task//\//_}.lock"; fi
        if ! flock -n "$fd"; then continue; fi
        if [[ -s "$root/scheduler/$task/result.json" ]]; then continue; fi
        chosen+=("$task")
        if (( ${#chosen[@]}==2 )); then break; fi
    done
    if (( ${#chosen[@]}==0 )); then log "finished"; exit 0; fi
    for tries in {1..120}; do
        stats=$(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        IFS=', ' read -r free util <<<"$stats"
        if (( free>=21500 && util<=12 )); then break; fi
        if (( tries==120 )); then log "unavailable"; exit 1; fi
        sleep 15
    done
    pids=()
    for task in "${chosen[@]}"; do
        log "start $task"
        nice -n 5 "$python" -B scripts/cnn_sv35_seed_scheduler.py "${task%/*}" "${task#*/}" --regenerated >>"$logs/scheduler_${task//\//_}.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if (( rc )); then log "failed ${chosen[*]}"; exit 1; fi
    log "complete ${chosen[*]}"
    exec 7>&- 8>&-
done
