#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:-10.120.16.27:/data/wenhao/DCR_equiv_20261218.QqqJtBVr}"
[[ "$src" == *:/* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/equiv/readout
mkdir -p "$root"
exec 9>"$root/fetch.lock"
flock -n 9 || exit 2
rsync -rt --delay-updates --safe-links --timeout=120 --chmod=D700,F600 \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
    --include='*/' --include='*.log' --include='val_scores.csv' --include='train_scores.csv' \
    --include='config.json' --include='result.json' --include='final.pt' --include='/probe/[012].json' --exclude='*' \
    -- "${src%/}/$root/" "$root/"
for f in "$root"/*/[012]/train.log; do
    echo "${f%/train.log}  $(tail -1 "$f")"
done
