#!/usr/bin/env bash
# Recompute the validation table when a new endpoint becomes available.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35/equiv
mkdir -p "$root/logs"
exec 9>"$root/logs/monitor.lock"
flock -w 14400 9 || exit 2
target="${1:-18}"
[[ "$target" == 12 || "$target" == 18 ]] || exit 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
python="${DCR_PYTHON:-/data/wenhao/DCR/.venv/bin/python}"
prev=-1
while true; do
    done_count=$(find "$root" -path '*/joint/result.json' -type f | wc -l)
    if (( done_count != prev )); then
        echo "$(date -Iseconds) published $done_count / $target"
        "$python" -B scripts/cnn_sv35_equiv_summary.py --json > "$root/summary.tmp"
        mv "$root/summary.tmp" "$root/summary.json"
        "$python" -B -c 'import json,sys; from scripts.cnn_sv35_equiv_summary import display; display(json.load(open(sys.argv[1])))' "$root/summary.json"
        prev=$done_count
    fi
    if (( done_count >= target )); then exit 0; fi
    active=0
    for file in "$root"/logs/GPU-*.lock; do
        [[ -f "$file" ]] || continue
        if ! flock -n "$file" true; then active=1; break; fi
    done
    if (( ! active )); then echo "No active queue workers"; exit 1; fi
    sleep 60
done
