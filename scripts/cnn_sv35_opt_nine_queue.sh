#!/usr/bin/env bash
# Reuse the frozen parent-0 members. One queue per available device.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index}"
shift
[[ "$gpu" =~ ^[0-9]+$ && "$#" -ge 1 ]] || exit 2
root=runs/cnn_p4_sv35/seeds
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$PWD/env/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
mkdir -p "$root/logs"
exec 9>"$root/logs/$CUDA_VISIBLE_DEVICES.lock"
flock -w 3600 9 || exit 2
for spec in "$@"; do
    [[ "$spec" =~ ^(fixed|sqrt):[3-8]$ ]] || exit 2
    for tries in {1..80}; do
        IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        if (( free>=17000 && util<=12 )); then break; fi
        if (( tries==80 )); then echo unavailable; exit 1; fi
        sleep 15
    done
    echo "$(date -Iseconds) starting GPU $gpu $spec"
    nice -n 5 "$python" -B scripts/cnn_sv35_opt_nine.py "${spec#*:}" "${spec%:*}"
done
echo "$(date -Iseconds) exit 0"
