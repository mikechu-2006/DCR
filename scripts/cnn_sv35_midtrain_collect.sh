#!/usr/bin/env bash
# Collect only this experiment. All player-based evaluation runs locally.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/midtrain
src=10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc/$out
mkdir -p "$out/logs"
exec 9>"$out/fetch.lock"
flock -n 9 || exit 2
fetch() {
    rsync -rt --delay-updates --safe-links --timeout=120 --chmod=D700,F600 \
        -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' --exclude='/plans/' \
        --include='*/' --include='*_scores.csv' --include='config.json' --include='result.json' \
        --include='final.pt' --include='*.log' --include='verified.json' --include='curve.npz' \
        --exclude='*' -- "$src/" "$out/"
}
complete() {
    local arm seed
    for arm in B F; do
        for seed in 0 1 2; do
            [[ -s "$out/$arm/$seed/verified.json" && -s "$out/$arm/$seed/curve.npz" ]] || return 1
        done
    done
}
if [[ ${1:-} != --wait ]]; then
    fetch
    exit 0
fi
while ((SECONDS < 23400)); do
    date -Iseconds
    if fetch; then
        for f in "$out"/logs/[012][BF].log; do
            [[ -f $f ]] || continue
            printf '%s ' "${f##*/}"
            tail -1 "$f"
        done
        if complete; then
            export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
            python -Bu scripts/cnn_sv35_midtrain_eval.py
            exit 0
        fi
    fi
    sleep 180
done
echo 'Incomplete scans' >&2
exit 1
