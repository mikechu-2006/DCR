#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
group="${1:?seed or adaptive}"
gpu="${2:?gpu}"
[[ "$group" =~ ^(adaptive|[012])$ && "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/oracle_cnn
mkdir -p "$root/logs" "$root/../seeds/logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$PWD/env/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$root/../seeds/logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
trap 'rc=$?; echo "$(date -Iseconds) exit $rc"' EXIT
need=12000
if [[ "$group" == adaptive ]]; then need=21000; fi
for tries in {1..40}; do
    IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    if ((free>=need && util<=15)); then break; fi
    sleep 15
done
((free>=need && util<=15)) || exit 2
echo "$(date -Iseconds) start $group GPU $gpu"
if [[ "$group" == adaptive ]]; then
    run_adaptive() {
        nice -n 5 "$python" -B scripts/cnn_sv35_oracle_adaptive.py "$1" --regenerated >> "$root/logs/adaptive_$1.log" 2>&1
    }
    run_adaptive soft &
    p=$!
    rc=0
    run_adaptive bt || rc=1
    wait "$p" || rc=1
    exit "$rc"
fi
nice -n 5 "$python" -B scripts/cnn_sv35_oracle_full.py "$group" --regenerated
