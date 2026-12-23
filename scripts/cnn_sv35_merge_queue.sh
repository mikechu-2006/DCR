#!/usr/bin/env bash
# Limit the total number of workers on each initially free device.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?gpu index}"
shift
[[ "$gpu" =~ ^[0-9]+$ && "$#" -ge 1 && "$#" -le 2 ]] || exit 2
root=runs/cnn_p4_sv35/seedmerge
logs="$root/logs"
mkdir -p "$logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
options=()
if [[ "${DCR_REGENERATED:-0}" == 1 ]]; then options=(--regenerated); fi
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
if (( free < 9000 * $# || util > 10 )); then echo "GPU unavailable"; exit 1; fi
worker() {
    local spec
    IFS=, read -ra specs <<< "$1"
    for spec in "${specs[@]}"; do
        echo "$(date -Iseconds) start $spec"
        case "$spec" in
        3|4) nice -n 5 "$python" -B scripts/cnn_sv35_extra_seeds.py "$spec" >>"$logs/$spec.log" 2>&1 || return 1 ;;
        mean[0-2]|solo[0-2]|aligned[01]|group[0-2]) nice -n 5 "$python" -B scripts/cnn_sv35_merge_train.py "$spec" "${options[@]}" >>"$logs/$spec.log" 2>&1 || return 1 ;;
        *) return 2 ;;
        esac
        echo "$(date -Iseconds) finished $spec"
    done
}
pids=()
for chain in "$@"; do worker "$chain" & pids+=("$!"); done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$(date -Iseconds) exit $status"
exit "$status"
