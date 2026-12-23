#!/usr/bin/env bash
# Two independent consumers of the six matched continuations. No GPU reservation.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index required}"
[[ "$gpu" == 0 || "$gpu" == 1 ]] || exit 2
p="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
root=runs/cnn_p4/rf15/h60_od
mkdir -p "$root/logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
exec 9>"$root/logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
for seed in 0 1 2; do
  for mode in head zero; do
    flag="$root/logs/${seed}_$mode"
    while [[ ! -f "$flag.done" ]]; do
      exec 8>"$flag.lock"
      if ! flock -n 8; then break; fi
      if [[ -f "$flag.done" ]]; then break; fi
      stats=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
      IFS=', ' read -r free util <<< "$stats"
      if (( free < 11000 || util > 10 )); then
        flock -u 8
        echo "$(date -Iseconds) GPU $gpu waiting, $free MiB free, $util percent utilization"
        sleep 30
        continue
      fi
      echo "$(date -Iseconds) GPU $gpu starting seed=$seed route=$mode"
      nice -n 5 "$p" -B scripts/cnn_h60_od_train.py --seed "$seed" --route "$mode" >> "$flag.log" 2>&1
      test -s "$root/$seed/$mode/diagnostics.json"
      test -s "$root/$seed/$mode/result.json"
      date -Iseconds > "$flag.done"
      echo "$(date -Iseconds) GPU $gpu done seed=$seed route=$mode"
    done
    exec 8>&-
  done
done
echo "$(date -Iseconds) GPU $gpu queue finished"
