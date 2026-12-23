#!/usr/bin/env bash
# Follow the matching independent trial once both workers have released its GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
s="${1:?source index}"
[[ "$s" == 0 || "$s" == 1 ]] || exit 2
g=$((s+1))
logs=runs/cnn_p4_sv35/seedmerge/logs
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$logs/$CUDA_VISIBLE_DEVICES.lock"
echo "$(date -Iseconds) waiting for pair $s"
flock -w 7200 9 || exit 2
grep -q 'exit 0' "$logs/pair$s.log" || exit 1
for i in {1..30}; do
    IFS=', ' read -r free util < <(nvidia-smi -i "$g" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    if (( free>=18000 && util<=10 )); then break; fi
    if (( i==30 )); then echo unavailable; exit 1; fi
    sleep 20
done
pids=()
for arm in member shared; do
    echo "$(date -Iseconds) starting $s $arm"
    nice -n 5 env/bin/python -B scripts/cnn_sv35_merge_shared.py "$s" "$arm" --regenerated >>"$logs/$arm$s.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$(date -Iseconds) exit $status"
exit "$status"
