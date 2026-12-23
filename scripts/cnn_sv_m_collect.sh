#!/usr/bin/env bash
# Only transfer the two stage endpoints and progress of each M control.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source_dir="${1:?Expected user@host:path}"
[[ "$source_dir" == *:* && "$source_dir" != -* ]] || exit 2
root=runs/cnn_p4/sv_extreme/M_no_sv
mkdir -p "$root"
exec 9>"$root/collect.lock"
flock -n 9 || exit 2
deadline=$((SECONDS + 10800))
while (( SECONDS < deadline )); do
    if timeout 120 rsync -rt --timeout=65 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' --include='/logs/' --include='/logs/*.log' \
        --include='/[012]/' --include='/[012]/M/' --include='/[012]/M/warm/' \
        --include='config.json' --include='result.json' --include='events.jsonl' \
        --include='val_scores.csv' --include='final.pt' --exclude='*' \
        -- "${source_dir%/}/$root/" "$root/"; then
        count=0
        for seed in 0 1 2; do
            if [[ -s "$root/$seed/M/result.json" && -s "$root/$seed/M/final.pt" && -s "$root/$seed/M/val_scores.csv" ]]; then
                count=$((count+1))
            fi
            if [[ -s "$root/logs/$seed.log" ]]; then tail -n1 "$root/logs/$seed.log"; fi
        done
        echo "$(date -Iseconds) finished $count/3"
        if (( count == 3 )); then exit 0; fi
    fi
    sleep 90
done
exit 1
