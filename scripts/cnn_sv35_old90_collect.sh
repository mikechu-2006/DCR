#!/usr/bin/env bash
# Fetch only artifacts from this run. With --wait, verify and score after all jobs finish.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/old90
mkdir -p "$out/logs"
exec 9>"$out/fetch.lock"
flock -n 9 || exit 2
hosts=(10.120.16.27 10.123.4.84)
dirs=(/data/wenhao/DCR_nocap_20261219.3q4fLVwU /data2/wenhao/DCR_nocap_20261219.CH3aiubc)
fetch() {
    local i src
    for i in 0 1; do
        src="${hosts[i]}:${dirs[i]}/$out"
        rsync -rt --delay-updates --safe-links --timeout=120 --chmod=D700,F600 \
            -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' --exclude='/plans/' --exclude='/logs/' \
            --include='*/' --include='*_scores.csv' --include='config.json' --include='result.json' \
            --include='final.pt' --exclude='*' -- "$src/" "$out/" || return 1
        rsync -rt --timeout=120 --chmod=D700,F600 -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
            --include='*.log' --exclude='*' -- "$src/logs/" "$out/logs/${hosts[i]}/" || return 1
    done
}
complete() {
    local seed arm
    for seed in 0 1 2; do
        for arm in V Old90 F P L; do
            [[ $arm == L && $seed == 0 ]] && continue
            [[ -s "$out/$arm/$seed/result.json" ]] || return 1
        done
    done
}
if [[ ${1:-} != --wait ]]; then
    fetch
    exit 0
fi
while ((SECONDS < 25200)); do
    date -Iseconds
    if fetch; then
        for f in "$out"/logs/*/[012]*.log; do
            [[ -f $f ]] || continue
            printf '%s ' "${f##*/}"
            tail -1 "$f"
        done
        if complete; then
            export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
            python -Bu scripts/cnn_sv35_old90_eval.py
            exit 0
        fi
    fi
    sleep 300
done
echo 'Timeout waiting for complete endpoints' >&2
exit 1
