#!/usr/bin/env bash
# Pull this run's checkpoints and prediction files. Keep local plan snapshots intact.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/lambda30
src=10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc
while true; do
    if rsync -rt --delay-updates --timeout=120 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --exclude='/plans/' --include='*/' --include='*.log' --include='val_scores.csv' \
        --include='final.pt' --include='config.json' --include='result.json' \
        --include='test_scores.csv' --include='meta.json' --exclude='*' \
        -- "$src/$out/" "$out/"; then
        stages=$(find "$out" -name result.json | wc -l)
        exports=$(find "$out" -name meta.json | wc -l)
        echo "$(date -Iseconds) $stages/18 stages $exports/9 exports"
        if grep -l '^Traceback' "$out"/*/A/*/train.log; then exit 1; fi
        if [[ $stages == 18 && $exports == 9 ]]; then exit 0; fi
        if [[ ${1:-} != --wait ]]; then break; fi
    elif [[ ${1:-} != --wait ]]; then
        exit 2
    fi
    sleep 150
done
