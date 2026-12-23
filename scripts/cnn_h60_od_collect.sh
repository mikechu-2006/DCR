#!/usr/bin/env bash
# Pull only the six new H60 runs. Remote training is independent of this process.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source_dir="${1:?Expected user@host:path}"
[[ "$source_dir" == *:* && "$source_dir" != -* ]] || exit 2
root=runs/cnn_p4/rf15/h60_od
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$root/logs"
exec 9>"$root/collect.lock"
flock -n 9 || exit 2
deadline=$((SECONDS + 28800))
files=(config.json events.jsonl result.json val_scores.csv final.pt diagnostics.json)
include=(--include=/logs/ '--include=/logs/*.log' '--include=/logs/*.done'
         '--include=/[012]/' '--include=/[012]/head/' '--include=/[012]/zero/')
for f in "${files[@]}"; do include+=("--include=/[012]/*/$f"); done

ready() {
    local seed=$1 mode f
    for mode in head zero; do
        [[ -s "$root/logs/${seed}_$mode.done" ]] || return 1
        for f in "${files[@]}"; do
            [[ -s "$root/$seed/$mode/$f" ]] || return 1
        done
    done
}

while true; do
    if timeout 180 rsync -rt --timeout=90 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' "${include[@]}" '--exclude=*' \
        -- "${source_dir%/}/$root/" "$root/"; then
        seeds=()
        for i in 0 1 2; do
            if ready "$i"; then seeds+=("$i"); fi
        done
        echo "$(date -Iseconds) completed pairs ${#seeds[@]}/3, seeds ${seeds[*]}"
        if (( ${#seeds[@]} == 3 )); then
            python -B scripts/cnn_h60_od_summary.py
            exit 0
        elif ready 0 && [[ ! -s "$root/summary_seeds_0.json" ]]; then
            python -B scripts/cnn_h60_od_summary.py --seeds 0
        fi
    else
        echo "$(date -Iseconds) transfer failed, will retry"
    fi
    if (( SECONDS >= deadline )); then
        echo "Local collection timed out. Remote workers are unaffected."
        exit 1
    fi
    sleep 240
done
