#!/usr/bin/env bash
# Up to two workers per device. Allow the resident display service and our own first slot.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35_nocap
gpu=$1
shift
[[ $gpu =~ ^[0-9]+$ && $# -gt 0 && $# -le 2 ]]
mkdir -p "$root/logs"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* ]]
exec 9>"$root/logs/$uuid.start.lock"
flock -n 9 || { echo "launch already in progress $gpu"; exit 0; }
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
util=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
active=0
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits)
while IFS=", " read -r pid name used; do
    [[ -z "$pid" ]] && continue
    if [[ "$name" == "/usr/bin/sunshine" ]] && ((used < 300)); then continue; fi
    if [[ $(readlink "/proc/$pid/cwd" || true) == "$PWD" ]] &&
       grep -Eq "scripts/cnn_sv35_nocap_(train|joint_u)\.py" "/proc/$pid/cmdline"; then
        active=$((active+1))
    else
        echo "GPU $gpu in use"; exit 3
    fi
done <<<"$apps"
if ((active + $# > 2 || free < 9216 * $# + 700 + 1700 * active || (active == 0 && util > 20))); then
    echo "Not idle $gpu $free MiB $util %"
    exit 3
fi
for item in "$@"; do
    [[ $item =~ ^([ABCRUV][012])+$ ]]
done
export CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DCR_PYTHON="${DCR_PYTHON:-../DCR/.venv/bin/python}"
for queue in "$@"; do
    nohup bash -c '
        set -eu
        root=runs/cnn_p4_sv35_nocap
        queue=$1
        while [[ -n $queue ]]; do
            arm=${queue:0:1}
            seed=${queue:1:1}
            queue=${queue:2}
            echo "$(date -Iseconds) start $arm $seed $CUDA_VISIBLE_DEVICES"
            if [[ $arm == V ]]; then
                nice -n 5 "$DCR_PYTHON" -Bu scripts/cnn_sv35_nocap_joint_u.py "$seed"
            else
                nice -n 5 "$DCR_PYTHON" -Bu scripts/cnn_sv35_nocap_train.py "$arm" "$seed"
            fi
            echo "$(date -Iseconds) done $arm $seed"
        done
    ' nocap "$queue" 9>&- </dev/null >>"$root/logs/$queue.log" 2>&1 &
    echo "$gpu $queue pid=$!"
done
sleep 8
