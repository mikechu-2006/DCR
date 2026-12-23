#!/usr/bin/env bash
# Collect only validation replays and the paired sweep endpoints.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:?host:relative project directory}"
[[ "$src" == *:* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/window
mkdir -p "$root"
exec 8>"$root/collect.lock"
flock -n 8 || exit 2
deadline=$((SECONDS+16200))
while (( SECONDS < deadline )); do
    if timeout 120 rsync -rt --timeout=80 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --include='/logs/' --include='/logs/*.log' --include='/[012]/' --include='/[012]/*/' \
        --include='config.json' --include='events.jsonl' --include='result.json' \
        --include='final.pt' --include='*.csv' --include='replay.json' \
        --include='test_meta.json' --exclude='*' -- "${src%/}/$root/" "$root/"; then
        done_count=0
        replay=0
        for s in 0 1 2; do
            if [[ -s "$root/$s/replay/replay.json" ]]; then replay=$((replay+1)); fi
            for a in H16 H120; do
                d="$root/$s/$a"
                if [[ -s "$d/test_meta.json" && -s "$d/test_scores.csv" && -s "$d/result.json" && -s "$d/final.pt" ]]; then
                    done_count=$((done_count + 1))
                fi
            done
        done
        echo "$(date -Iseconds) replay $replay/3 trained $done_count/6"
        if (( replay==3 && done_count==6 )); then exit 0; fi
        if grep -qE '(failed | unavailable$)' "$root"/logs/worker*.log; then exit 1; fi
    fi
    sleep "${DCR_POLL_SECONDS:-90}"
done
exit 1
