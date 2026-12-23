#!/usr/bin/env bash
# Run on the analysis host. Fetch only the new endpoints and small logs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:?Provide host:path to the project copy}"
[[ "$src" == *:* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/length
mkdir -p "$root"
exec 8>"$root/collect.lock"
flock -n 8 || exit 2
deadline=$((SECONDS + 28800))
while (( SECONDS < deadline )); do
    if timeout 180 rsync -rt --timeout=90 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --include='/logs/' --include='/logs/*.log' --include='/logs/*.failed' \
        --include='/[012]/' --include='/[012]/*/' --include='/[012]/*/warm/' \
        --include='config.json' --include='events.jsonl' --include='result.json' \
        --include='final.pt' --include='val_scores.csv' --include='test_scores.csv' \
        --include='test_meta.json' --exclude='*' -- "${src%/}/$root/" "$root/"; then
        done_count=0
        for s in 0 1 2; do
            for a in M L XL H60 R60; do
                d="$root/$s/$a"
                if [[ -s "$d/test_meta.json" && -s "$d/test_scores.csv" && -s "$d/result.json" && -s "$d/final.pt" ]]; then
                    done_count=$((done_count + 1))
                fi
            done
        done
        echo "$(date -Iseconds) completed $done_count/15"
        if (( done_count == 15 )); then exit 0; fi
        if compgen -G "$root/logs/*.failed" >/dev/null; then
            cat "$root"/logs/*.failed
            exit 1
        fi
    fi
    sleep "${DCR_POLL_SECONDS:-120}"
done
exit 1
