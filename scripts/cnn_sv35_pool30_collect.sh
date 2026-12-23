#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35/pool30
mkdir -p "$root"
exec 9>"$root/collect.lock"
flock -n 9 || exit 2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
prev=-1
while ((SECONDS<86400)); do
    date -Iseconds
    if rsync -rt --delay-updates --safe-links --timeout=120 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --include='*/' --include='*.log' --include='val_scores.csv' --include='final.pt' \
        --include='config.json' --include='result.json' --exclude='*' \
        -- "10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc/$root/" "$root/"; then
        count=$(find "$root" -name result.json | wc -l)
        echo "$count of 24 stage reports"
        if ((count!=prev)); then
            if python -Bu scripts/cnn_sv35_pool30_eval.py; then
                prev=$count
                if ((count==24)); then
                    python -B scripts/cnn_experiment_index.py --write --find pool30/ --check
                    exit 0
                fi
            fi
        fi
    fi
    [[ ${1:-} == --wait ]] || exit 0
    sleep 180
done
exit 1
