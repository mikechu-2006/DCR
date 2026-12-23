#!/usr/bin/env bash
# Collect only this experiment's logs, endpoint and prediction files.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35/nohh
mkdir -p "$root"
exec 9>"$root/collect.lock"
flock -n 9 || exit 2
while true; do
    if rsync -rt --safe-links --delay-updates --timeout=120 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --exclude='plans/' --include='*/' --include='*.log' --include='val_scores.csv' \
        --include='test_scores.csv' --include='meta.json' --include='config.json' \
        --include='final.pt' --include='result.json' --exclude='*' \
        -- "10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc/$root/" "$root/"; then
        date -Iseconds
        for i in 0 1 2; do tail -1 "$root/$i.log"; done
        if grep -qE 'Traceback|CUDA error|OutOfMemoryError' "$root"/[012].log; then exit 3; fi
        if [[ $(find "$root" -name result.json | wc -l) == 6 && $(find "$root" -name meta.json | wc -l) == 6 ]]; then
            echo 'All endpoints and exports collected'
            exit 0
        fi
    elif [[ ${1:-} != --wait ]]; then exit 4; fi
    [[ ${1:-} == --wait ]] || exit 0
    ((SECONDS<14400)) || exit 5
    sleep 150
done
