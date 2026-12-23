#!/usr/bin/env bash
# Launch on a free 24 GiB GPU. Two 8 GiB-capped processes per card.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index}"
kind="${2:?budget or factors}"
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
flock -n 9 || exit 2
exec >>"$logs/${kind}_gpu$gpu.log" 2>&1
log() { echo "$(date -Iseconds) GPU $gpu $*"; }
log "worker started"
if [[ "$kind" == budget ]]; then
    tasks=(0/baseline 1/baseline 2/baseline 0/fresh 1/fresh 2/fresh 0/replay 1/replay 2/replay)
elif [[ "$kind" == factors ]]; then
    tasks=(factors/W00 factors/W11 factors/W01 factors/W10)
elif [[ "$kind" == crossed ]]; then
    tasks=(factors/{0000,1111,0011,1100,0101,1010,0110,1001,0001,1110,0010,1101,0100,1011,0111,1000,order0,order1,copy0,copy1})
else
    exit 2
fi
for pass in {1..800}; do
    pending=0
    chosen=()
    for task in "${tasks[@]}"; do
        [[ -s "$root/$task/result.json" ]] && continue
        pending=1
        if (( ${#chosen[@]}==0 )); then fd=7; exec 7>"$logs/${task//\//_}.lock"
        else fd=8; exec 8>"$logs/${task//\//_}.lock"; fi
        if ! flock -n "$fd"; then continue; fi
        if [[ -s "$root/$task/result.json" ]]; then continue; fi
        chosen+=("$task")
        if (( ${#chosen[@]}==2 )); then break; fi
    done
    if (( ! pending || ${#chosen[@]}==0 )); then log "finished"; exit 0; fi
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
        if [[ "$kind" == budget ]]; then args=(budget "${task%/*}" "${task#*/}")
        else args=(factors "${task#*/}"); fi
        nice -n 5 "$python" -B scripts/cnn_sv35_seed_host.py "${args[@]}" >>"$logs/${task//\//_}.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if (( rc )); then log "failed ${chosen[*]}"; exit 1; fi
    log "complete ${chosen[*]}"
    exec 7>&- 8>&-
done
