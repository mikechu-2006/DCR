#!/usr/bin/env bash
# A second pass on identical batches with higher learning rates.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index}"
rule="${2:?schedule}"
shift 2
[[ "$gpu" =~ ^[0-3]$ && "$rule" =~ ^(sqrt|moderate)$ && "$#" -ge 1 ]] || exit 2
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
echo "$(date -Iseconds) waiting on GPU $gpu"
flock -w 5400 9 || { echo "lock unavailable"; exit 2; }
extra=()
if [[ "${DCR_REGENERATED:-0}" == 1 ]]; then extra=(--regenerated); fi
for tries in {1..80}; do
    IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    if (( free>=16800 && util<=12 )); then break; fi
    if (( tries==80 )); then echo unavailable; exit 1; fi
    sleep 15
done
for group in "$@"; do
    [[ "$group" =~ ^(3|9|27):[0-9]+(,[0-9]+)*$ ]] || exit 2
    IFS=, read -r -a members <<< "${group#*:}"
    echo "$(date -Iseconds) starting GPU $gpu $rule $group"
    nice -n 5 "$python" -B scripts/cnn_sv35_opt_divide.py "${group%:*}" "${members[@]}" --rule "$rule" "${extra[@]}"
done
echo "$(date -Iseconds) exit 0"
