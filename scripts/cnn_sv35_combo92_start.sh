#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
arm=$1
gpu=$2
[[ $gpu =~ ^[012]$ && $arm =~ ^(BT|N015)$ ]]
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $uuid != GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5 ]]
export CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
out=runs/cnn_p4_sv35/combo92/$arm
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 2
free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
[[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) && $free -ge 12000 ]]
echo "$(date -Iseconds) $uuid $arm"
nice -n 5 ../DCR/.venv/bin/python -Bu scripts/cnn_sv35_combo92_train.py "$arm"
echo "$(date -Iseconds) complete $arm"
