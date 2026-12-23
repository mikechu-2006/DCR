#!/usr/bin/env bash
# Start one worker per idle card. Each worker checks availability before each job.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base=runs/cnn_p4_sv35/equiv
root="$base/readout"
mkdir -p "$root/logs" "$base/extension/logs"
idle_card() {
    [[ -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits)" ]] &&
    (( $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) >= 16000 )) &&
    (( $(nvidia-smi -i "$1" --query-gpu=utilization.gpu --format=csv,noheader,nounits) <= 20 ))
}
if [[ $# == 0 ]]; then
    for gpu in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
        idle_card "$gpu" || continue
        nohup bash scripts/cnn_sv35_readout_queue.sh "$gpu" </dev/null >> "$root/logs/$gpu.log" 2>&1 &
        echo "GPU=$gpu worker=$!"
    done
    exit 0
fi
gpu="$1"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-/data/wenhao/DCR/.venv/bin/python}"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* && -x "$python" ]] || exit 2
exec 9>"$base/extension/logs/$uuid.lock"
flock -n 9 || exit 0
export CUDA_VISIBLE_DEVICES="$uuid"
for arm in L S T U TU; do
    case "$arm" in
        S|L) script=scripts/cnn_sv35_scale_train.py ;;
        *) script=scripts/cnn_sv35_du_train.py ;;
    esac
    [[ -f "$script" ]] || continue
    for seed in 0 1 2; do
        folder="$root/$arm/$seed"
        mkdir -p "$folder"
        exec 8>"$folder/claim.lock"
        flock -n 8 || continue
        [[ ! -s "$folder/result.json" ]] || continue
        idle_card "$gpu" || { echo "GPU $gpu unavailable, releasing"; exit 0; }
        echo "$(date -Iseconds) Start $arm $seed"
        nice -n 5 "$python" -Bu "$script" "$arm" "$seed" >> "$folder/train.log" 2>&1
        echo "$(date -Iseconds) Done $arm $seed"
        sleep 3
    done
done
