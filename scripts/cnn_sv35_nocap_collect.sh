#!/usr/bin/env bash
# Fetch only this experiment's endpoints and progress logs. All labels stay local.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35_nocap
mkdir -p "$root"
exec 9>"$root/fetch.lock"
flock -n 9 || exit 2
if (($# == 0)); then
    set -- 10.120.16.27:/data/wenhao/DCR_nocap_20261219.3q4fLVwU \
        10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc
fi
for src in "$@"; do
    [[ "$src" == *:/* && "$src" != -* ]] || exit 2
    rsync -rt --delay-updates --safe-links --timeout=150 --chmod=D700,F600 \
       -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
       --include='*/' --include='*.log' --include='*_scores.csv' --include='config.json' \
       --include='result.json' --include='final.pt' --exclude='*' \
       -- "${src%/}/$root/" "$root/"
done
for file in "$root"/logs/*.log; do
    printf '%s ' "${file##*/}"
    tail -1 "$file"
done
