#!/usr/bin/env bash
# Run one independent H60 member per available GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
parent="${1:?parent schedule}"
member="${2:?member}"
gpu="${3:?GPU index}"
[[ "$parent" =~ ^[012]$ && "$member" =~ ^[012]$ && "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/seeds/split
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
for tries in {1..40}; do
    IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    if (( free>=21500 && util<=12 )); then break; fi
    if (( tries==40 )); then echo unavailable; exit 1; fi
    sleep 15
done
echo "$(date -Iseconds) starting $parent $member GPU $gpu"
nice -n 5 "$python" -B scripts/cnn_sv35_seed_split.py "$parent" "$member" --regenerated
echo "$(date -Iseconds) exit 0"
