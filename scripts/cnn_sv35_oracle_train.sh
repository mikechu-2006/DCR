#!/usr/bin/env bash
# Matched, independent M runs. Reuse original BT warm endpoints.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
group="${1:?seed or bt}"
gpu="${2:?gpu}"
[[ "$group" =~ ^(bt|[012])$ && "$gpu" =~ ^[0-9]+$ ]] || exit 2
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
reserve_device() {
  local need=$1 free util
  for tries in {1..60}; do
    IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    if (( free>=need && util<=15 )); then return; fi
    sleep 15
  done
  echo unavailable
  return 1
}
run_member() {
    echo "$(date -Iseconds) start $1 $2 GPU $gpu"
    nice -n 5 "$python" -B scripts/cnn_sv35_oracle_train.py "$1" "$2" --regenerated >>"$root/logs/$1_$2.log" 2>&1 || return $?
    echo "$(date -Iseconds) done $1 $2"
}
if [[ "$group" == bt ]]; then
    for seed in 0 1 2; do
        reserve_device 12000
        run_member "$seed" bt
    done
else
    reserve_device 21000
    run_member "$group" soft &
    p=$!
    rc=0
    run_member "$group" mse || rc=1
    wait "$p" || rc=1
    if (( rc != 0 )); then echo "exit 1"; exit 1; fi
fi
echo "$(date -Iseconds) exit 0"
