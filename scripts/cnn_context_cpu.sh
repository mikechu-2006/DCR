#!/usr/bin/env bash
# CPU fallback. Wait for an already-running warm job, resume at checkpoints,
# then run one seed at a time to keep host memory bounded.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out="${DCR_CONTEXT_DIR:-runs/cnn_p4/context_cpu}"
py="${DCR_PYTHON:-python}"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-5}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-5}"
mkdir -p "$out/logs"
exec 9>"$out/matrix.lock"
flock -n 9
for s in 0 1 2; do
    if [[ -e "$out/pause" ]]; then exit 0; fi
    echo "$(date -Iseconds) waiting for seed $s"
    # run_lock in dcr.cnn_history_train protects the warm checkpoint.
    flock "$out/seed-$s.lock" true
    if [[ -e "$out/pause" ]]; then exit 0; fi
    common=(--seed "$s" --run-dir "$out" --device cpu --max-frames 100000)
    echo "$(date -Iseconds) warm $s"
    "$py" -B -m dcr.cnn_history_train --stage warm --arms A "${common[@]}" >> "$out/logs/warm_$s.log" 2>&1
    if [[ -e "$out/pause" ]]; then exit 0; fi
    echo "$(date -Iseconds) frozen $s"
    "$py" -B scripts/cnn_context_train.py "${common[@]}" >> "$out/logs/frozen_$s.log" 2>&1
    echo "$(date -Iseconds) partial summary $s"
    "$py" -B scripts/cnn_context_summary.py --run-dir "$out" --seeds "$s" > "$out/logs/summary_$s.log" 2>&1
done
"$py" -B scripts/cnn_context_summary.py --run-dir "$out" > "$out/logs/summary.log" 2>&1
echo "$(date -Iseconds) complete"
