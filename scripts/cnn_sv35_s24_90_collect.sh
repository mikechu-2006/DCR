#!/usr/bin/env bash
# Download the three S24 continuations and cross-fit on the original local validation set.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/gap_order/S24/to90
host=10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc
mkdir -p "$out/logs"
exec 9>"$out/logs/collect.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for ((i=0;i<240;i++)); do
    if rsync -rt --timeout=90 --checksum --max-size=5m \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3' \
        --include='/logs/' --include='/logs/*.log' --include='/[012]/' \
        --include='final.pt' --include='config.json' --include='result.json' --include='val_scores.csv' \
        --exclude='*' "$host/$out/" "$out/"; then
        if [[ -s "$out/0/result.json" && -s "$out/1/result.json" && -s "$out/2/result.json" ]]; then
            python -Bu scripts/cnn_sv35_s24_90_eval.py
            exit 0
        fi
        if grep -Eq 'Traceback|CUDA out of memory|FloatingPointError' "$out"/logs/[012].log 2>/dev/null; then
            echo 'Review training errors' >&2
            exit 3
        fi
    else
        echo "$(date -Is) sync failed"
    fi
    sleep 180
done
exit 1
