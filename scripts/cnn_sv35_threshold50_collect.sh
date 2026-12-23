#!/usr/bin/env bash
# Collect only the assigned seeds, no checkpoints in progress or symbolic links.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/threshold50
mkdir -p "$out/logs"
exec 9>"$out/logs/collect.lock"
flock -n 9
pull() {
    local seeds=$1 src=$2
    rsync -rt --checksum --timeout=120 --chmod=D700,F600 --delay-updates \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3' \
        --exclude='latest.pt' --exclude='job.lock' \
        --include="/logs/" --include="/logs/[$seeds].*.log" \
        --include='/Old50/' --include='/Old50/V/' --include="/Old50/V/[$seeds]/" \
        --include="/Old50/V/[$seeds]/curve.npz" --include="/Old50/V/[$seeds]/verified.json" \
        --include='/Fixed60/' --include='/MidB50/' --include='/*/[BV]/' \
        --include="/Fixed60/[BV]/[$seeds]/***" --include="/MidB50/[BV]/[$seeds]/***" \
        --exclude='*' --max-size=6m "$src/$out/" "$out/"
}
for ((i=0; i<300; ++i)); do
    if pull 0 10.120.16.27:/data/wenhao/DCR_nocap_20261219.3q4fLVwU && \
       pull 12 10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc; then
        count=$(find "$out" -path '*/V/?/verified.json' -type f | wc -l)
        echo "$(date -Iseconds) $count/9"
        if ((count == 9)); then exit 0; fi
    else
        [[ ${1:-} == --wait ]] || exit 1
    fi
    [[ ${1:-} == --wait ]] || exit 0
    sleep 120
done
exit 1
