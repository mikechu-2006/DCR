#!/usr/bin/env bash
# Each GPU runs two H60 phases, each limited to 8 GiB, from distinct starts.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
seed="${1:?seed}"
gpu="${2:?GPU index}"
[[ "$seed" =~ ^[012]$ && "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/seeds/tail
mkdir -p "$root/logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$PWD/env/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$root/../logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
for tries in {1..80}; do
    IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    if (( free>=21500 && util<=12 )); then break; fi
    if (( tries==80 )); then echo unavailable; exit 1; fi
    sleep 15
done
pids=()
for stage in extension joint; do
    echo "$(date -Iseconds) starting $stage $seed GPU $gpu"
    nice -n 5 "$python" -B scripts/cnn_sv35_seed_tail.py "$seed" "$stage" --regenerated >>"$root/logs/${stage}_$seed.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "$(date -Iseconds) exit $rc"
exit "$rc"
