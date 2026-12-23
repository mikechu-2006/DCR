#!/usr/bin/env bash
# One small inference process, only alongside our own training or on an idle GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/equiv/readout/probe
mkdir -p "$root"
exec 8>"$root/probe.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-/data/wenhao/DCR/.venv/bin/python}"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* && -x "$python" ]] || exit 2
export CUDA_VISIBLE_DEVICES="$uuid"
for s in 0 1 2; do
    [[ ! -s "$root/$s.json" ]] || continue
    (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) >= 13500 )) || exit 3
    for pid in $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits); do
        [[ "$(readlink "/proc/$pid/cwd" || true)" == "$PWD" ]] || exit 3
    done
    echo "$(date -Iseconds) start length probe $s"
    nice -n 10 "$python" -Bu scripts/cnn_sv35_length_probe.py "$s" --archive events.npz
done
