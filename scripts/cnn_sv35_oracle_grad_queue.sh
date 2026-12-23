#!/usr/bin/env bash
# Run once the paired fixed-budget job has exited successfully.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
seed="${1:?0, 1, 2}"
gpu="${2:?gpu index}"
[[ "$seed" =~ ^[012]$ && "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/oracle_cnn
log="$root/logs/full_$seed.log"
trap 'rc=$?; echo "$(date -Iseconds) exit $rc"' EXIT
echo "$(date -Iseconds) waiting for seed $seed"
for tries in {1..180}; do
    if tail -n1 "$log" | grep -q 'exit 0$'; then break; fi
    if tail -n1 "$log" | grep -Eq 'exit [1-9]'; then exit 1; fi
    sleep 15
done
[[ -s "$root/$seed/soft/full/result.json" ]] || exit 1
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$PWD/env/bin/python}"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
exec 9>"$root/../seeds/logs/$CUDA_VISIBLE_DEVICES.lock"
flock -w 30 9 || exit 2
for tries in {1..20}; do
    IFS=', ' read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    if ((free>=12000 && util<=15)); then break; fi
    sleep 15
done
((free>=12000 && util<=15)) || exit 2
echo "$(date -Iseconds) start seed $seed GPU $gpu"
nice -n 5 "$python" -B scripts/cnn_sv35_oracle_grad.py "$seed" --regenerated
