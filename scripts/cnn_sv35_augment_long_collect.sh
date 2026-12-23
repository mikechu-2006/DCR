#!/usr/bin/env bash
# Fetch just the paired long run, including the optimizer counter for verification.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:-10.120.16.27:/data/wenhao/DCR_equiv_20261218.QqqJtBVr}"
[[ "$src" == *:/* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/equiv/long_cosine
folder="$root/70/0"
mkdir -p "$folder"
exec 9>"$root/fetch.lock"
flock -n 9 || exit 2
rsync -rt --delay-updates --safe-links --timeout=120 --chmod=D700,F600 \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
    --include='*/' --include='*.log' --include='val_scores.csv' --include='train_scores.csv' \
    --include='config.json' --include='metrics.json' --include='result.json' \
    --include='snapshot.pt' --include='final.pt' --include='latest.pt' --exclude='*' \
    -- "${src%/}/$folder/" "$folder/"
tail -5 "$folder/train.log"
