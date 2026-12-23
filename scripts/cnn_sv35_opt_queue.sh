#!/usr/bin/env bash
# Arguments: GPU index followed by waves, e.g. "strong:0,zero:0" "base:0".
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index}"
shift
[[ "$gpu" =~ ^[0-9]+$ && "$#" -gt 0 ]] || exit 2
root=runs/cnn_p4_sv35/seeds/opt
mkdir -p "$root/logs" "$root/../logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$PWD/env/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$root/../logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
extra=()
if [[ "${DCR_REGENERATED:-0}" == 1 ]]; then extra=(--regenerated); fi
for wave in "$@"; do
    IFS=, read -r -a jobs <<< "$wave"
    (( ${#jobs[@]} <= 2 )) || exit 2
    min=0
    for pair in "${jobs[@]}"; do
        [[ "$pair" =~ ^(base|zero|strong|flat|wide):[012]$ ]] || exit 2
        if [[ "$pair" == wide:* ]]; then min=$((min+12500)); else min=$((min+9600)); fi
    done
    for tries in {1..60}; do
        IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        if (( free>=min && util<=12 )); then break; fi
        if (( tries==60 )); then echo unavailable; exit 1; fi
        sleep 15
    done
    pids=()
    for pair in "${jobs[@]}"; do
        arm="${pair%:*}"
        seed="${pair#*:}"
        echo "$(date -Iseconds) starting $arm $seed GPU $gpu"
        nice -n 5 "$python" -B scripts/cnn_sv35_opt_train.py "$seed" "$arm" "${extra[@]}" >>"$root/logs/${arm}_$seed.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if (( rc )); then echo "$(date -Iseconds) exit $rc"; exit "$rc"; fi
done
echo "$(date -Iseconds) exit 0"
