#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:?host:project}"
[[ "$src" == *:* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/seeds
mkdir -p "$root"
deadline=$((SECONDS+23000))
while ((SECONDS<deadline)); do
    if timeout 110 rsync -rt --timeout=80 --chmod=D700,F600 -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --include='/batch/' --include='/batch/[012]/' --include='/batch/[012]/*/' --include='/batch/[012]/*/step*/' \
        --include='/gradient/' --include='*.log' --include='*.json' --include='final.pt' --include='*_scores.csv' \
        --exclude='*' -- "${src%/}/$root/" "$root/"; then
        echo "$(date -Iseconds) batch $(find "$root/batch" -name result.json|wc -l)/9"
        if grep -qE ' (failed |unavailable$)' "$root/batch/queue.log"; then exit 1; fi
        if grep -q 'finished$' "$root/batch/queue.log"; then exit 0; fi
    fi
    sleep 95
done
exit 1
