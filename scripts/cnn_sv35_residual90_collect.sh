#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
host84=10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc
host27=10.120.16.27:/data/wenhao/DCR_nocap_20261219.3q4fLVwU
out=runs/cnn_p4_sv35/gap_order/residual90
mkdir -p "$out/logs"
exec 9>"$out/logs/collect.lock"
flock -w 360 9
pull() {
    local host=$1
    shift
    rsync -rt --checksum --timeout=100 --max-size=5m \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 -o ServerAliveCountMax=3' \
        --exclude='/plans/' "$@" --include='*/' --include='*.log' --include='final.pt' --include='config.json' --include='result.json' --include='val_scores.csv' \
        --exclude='*' "$host/$out/" "$out/"
}
for ((i=0;i<400;i++)); do
    if [[ ! -s "$out/Residual/to90/2/result.json" ]]; then
        pull "$host84" --exclude='/Confidence/' --exclude='/Random/' || echo "$(date -Is) error 84"
    fi
    pull "$host27" --exclude='/Base/' --exclude='/Residual/' --exclude='/Random/' || echo "$(date -Is) error 27"
    n=$(find "$out"/{Base,Residual,Confidence} -name result.json 2>/dev/null | wc -l || true)
    echo "$(date -Is) $n/27"
    if ((n==27)); then exit 0; fi
    if tail -1 "$out/logs/queue27.log" | grep -q ' done \[('; then exit 2; fi
    sleep 180
done
exit 1
