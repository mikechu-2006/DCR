#!/usr/bin/env bash
# Reuse the gradient probe card after it finishes. The other worker skips completed tasks.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35/seeds
gpu="${1:?device number}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
exec 9>"$root/gradient/step.lock"
flock -n 9 || exit 2
wait_for_gpu(){
    local free util idle=0
    for i in {1..100}; do
        IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        if (( free>=8500 && util<10 )); then idle=$((idle+1)); else idle=0; fi
        if (( idle>=3 )); then return 0; fi
        sleep 12
    done
    return 1
}
for i in {1..120}; do
    if grep -qx Done "$root/gradient/adam.log"; then break; fi
    sleep 12
done
grep -qx Done "$root/gradient/adam.log"
wait_for_gpu
echo "$(date -Iseconds) starting finite changes"
nice -n 10 "$python" -B scripts/cnn_sv35_seed_step.py
for s in 2 1 0; do
    if grep -q 'start ./balanced' "$root/batch/queue.log"; then break; fi
    if [[ -s "$root/batch/$s/balanced/result.json" ]]; then continue; fi
    wait_for_gpu
    if grep -q 'start ./balanced' "$root/batch/queue.log"; then break; fi
    echo "$(date -Iseconds) start $s/balanced"
    nice -n 10 "$python" -B scripts/cnn_sv35_seed_batch.py "$s" balanced
done
echo "$(date -Iseconds) finished"
