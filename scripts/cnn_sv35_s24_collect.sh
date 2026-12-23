#!/usr/bin/env bash
# Only download results from the three S24 runs. Leave local schedules untouched.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/gap_order/S24
host=10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc
mkdir -p "$out/logs"
exec 9>"$out/logs/collect.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sync_s24_results() {
    rsync -rt --timeout=90 --checksum --max-size=5m \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3' \
        --include='/logs/' --include='/logs/*.log' --include='/D/' --include='/D/**/' \
        --include='final.pt' --include='config.json' --include='result.json' --include='val_scores.csv' \
        --exclude='*' "$host/$out/" "$out/"
}
for ((i=0;i<240;i++)); do
    if sync_s24_results; then
        for stage in warm joint extension; do
            case "$stage" in
                extension) paths=("$out"/D/bt/{0,1,2}/result.json);;
                *) paths=("$out"/D/A/{0,1,2}/"$stage"/result.json);;
            esac
            complete=1
            for path in "${paths[@]}"; do
                [[ -s $path ]] || complete=0
            done
            if ((complete)) && [[ ! -s "$out/validation.$stage.json" ]]; then
                python -Bu scripts/cnn_sv35_s24_eval.py --stage "$stage"
            fi
        done
        echo "$(date -Is) received $(find "$out/D" -name result.json | wc -l)/9 stages"
        if [[ -s "$out/validation.extension.json" ]]; then exit 0; fi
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
