#!/usr/bin/env bash
# Start the crossed controls on the same two devices after the budget jobs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35/seeds
logs="$root/logs"
exec 6>"$logs/chain.lock"
flock -n 6 || exit 2
for i in {1..500}; do
    if grep -qE '(failed | unavailable$)' "$logs"/budget_gpu*.log; then exit 1; fi
    if [[ $(grep -hl ' GPU [0-9]* finished$' "$logs"/budget_gpu*.log | wc -l) -eq "$#" ]]; then break; fi
    sleep 20
done
for seed in 0 1 2; do
    for a in baseline fresh replay; do
        [[ -s "$root/$seed/$a/result.json" ]] || exit 1
    done
done
for phase in factors crossed; do
    echo "$(date -Iseconds) Start $phase"
    pids=()
    for gpu in "$@"; do
        bash scripts/cnn_sv35_seed_queue.sh "$gpu" "$phase" &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if (( rc )); then exit 1; fi
    for a in W00 W01 W10 W11; do [[ -s "$root/factors/$a/result.json" ]] || exit 1; done
done
test "$(find "$root/factors" -name result.json |wc -l)" -eq 24
echo "$(date -Iseconds) Done"
