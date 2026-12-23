#!/usr/bin/env bash
# Launch at most one HA continuation on a currently idle GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base=runs/cnn_p4_sv35/equiv
folder="$base/long_cosine/70/0"
mkdir -p "$folder" "$base/extension/logs"
exec 8>"$folder/launch.lock"
flock -n 8 || { echo "Already running"; exit 0; }
if [[ -s "$folder/result.json" ]]; then echo "Already completed"; exit 0; fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-/data/wenhao/DCR/.venv/bin/python}"
[[ -x "$python" ]] || exit 2
for gpu in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ "$uuid" == GPU-* ]] || continue
    exec 9>"$base/extension/logs/$uuid.lock"
    flock -n 9 || continue
    [[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || continue
    (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) >= 16000 )) || continue
    (( $(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits) <= 20 )) || continue
    export CUDA_VISIBLE_DEVICES="$uuid"
    nohup nice -n 5 "$python" -Bu scripts/cnn_sv35_augment_long.py </dev/null >> "$folder/train.log" 2>&1 &
    echo "$(date -Iseconds) HA long seed=0 GPU=$gpu worker=$!" | tee -a "$folder/launch.log"
    exit 0
done
echo "No idle GPU"
exit 3
