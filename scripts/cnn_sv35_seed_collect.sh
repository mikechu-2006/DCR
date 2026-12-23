#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:?user@host:/absolute/path}"
[[ "$src" == *:/* && "$src" != -* ]] || exit 2
target="${2:?number of expected results}"
[[ "$target" =~ ^[1-9][0-9]*$ ]] || exit 2
root=runs/cnn_p4_sv35/seeds
mkdir -p "$root"
exec 9>"$root/collect.lock"
flock -n 9 || exit 2
deadline=$((SECONDS+24000))
while (( SECONDS<deadline )); do
    if timeout 130 rsync -rt --timeout=90 --chmod=D700,F600 -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --include='/logs/' --include='/logs/*.log' --include='/[012]/' --include='/[012]/*/' \
        --include='/[012]/*/step*/' --include='/factors/' --include='/factors/*/' \
        --include='/lr/' --include='/lr/[012]/' --include='/lr/[012]/*/' --include='/lr/[012]/*/step*/' \
        --include='result.json' --include='metrics.json' --include='final.pt' --include='*_scores.csv' \
        --exclude='*' -- "${src%/}/$root/" "$root/"; then
        done_count=$(find "$root" -mindepth 3 -maxdepth 4 -name result.json |grep -E '/seeds/(factors|[012]|lr/[012])/[^/]+/result.json$'|wc -l || true)
        echo "$(date -Iseconds) $done_count/$target"
        if (( done_count>=target )); then exit 0; fi
        if grep -Eq ' (failed |unavailable$)' "$root"/logs/*_gpu*.log; then exit 1; fi
    fi
    sleep "${DCR_POLL_SECONDS:-90}"
done
exit 1
