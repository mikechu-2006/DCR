#!/usr/bin/env bash
# Acquire only fixed endpoint artifacts, intermediate development metrics and logs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:?host:remote_project}"
mode="${2:?extra, restart or same}"
[[ "$src" == *:* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/seedmerge
mkdir -p "$root"
exec 8>"$root/$mode.collect.lock"
flock -n 8 || exit 2
case "$mode" in
    extra) targets=(3/H60 4/H60); workers=(train34);;
    restart) targets=(continue/{mean,solo}{0,1,2}); workers=(pair{0,1,2});;
    same) targets=(same/{shared,member}{0,1}); workers=(matched{0,1});;
    *) exit 2;;
esac
deadline=$((SECONDS+14400))
while (( SECONDS < deadline )); do
    if timeout 160 rsync -rt --timeout=90 --chmod=D700,F600 -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --include='*/' --include='*.log' --include='*.csv' --include='*.json' --include='events.jsonl' \
        --include='final.pt' --exclude='*' -- "${src%/}/$root/" "$root/"; then
        got=0
        for t in "${targets[@]}"; do
            if [[ -s "$root/$t/result.json" && -s "$root/$t/final.pt" && ( "$mode" == same || ( -s "$root/$t/test_meta.json" && -s "$root/$t/test_scores.csv" ) ) ]]; then
                got=$((got+1))
            fi
        done
        done_workers=0
        for w in "${workers[@]}"; do
            if [[ -s "$root/logs/$w.log" ]]; then
                if grep -qE 'exit [^0]|unavailable' "$root/logs/$w.log"; then exit 1; fi
                if grep -qE 'exit 0' "$root/logs/$w.log"; then done_workers=$((done_workers+1)); fi
            fi
        done
        echo "$(date -Iseconds) $mode $got/${#targets[@]} workers $done_workers/${#workers[@]}"
        if (( got == ${#targets[@]} && done_workers == ${#workers[@]} )); then exit 0; fi
    fi
    sleep "${DCR_POLL_SECONDS:-80}"
done
exit 1
