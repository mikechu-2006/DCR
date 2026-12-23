#!/usr/bin/env bash
# Pull only the current CNN runs. Use the issued experiment path, not a parent directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source_dir="${1:?user@host:/path/to/project}"
[[ "$source_dir" =~ ^[a-zA-Z0-9_.@-]+:/[a-zA-Z0-9_./-]+$ ]] || exit 2
root=runs/cnn_p4_sv35/oracle_cnn
mkdir -p "$root/logs"
rsync -rt --safe-links --timeout=90 --chmod=D700,F600 -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
    --include='/logs/' --include='/logs/full_*.log' --include='/logs/adaptive_*.log' --include='/logs/grad_*.log' \
    --include='/[012]/' --include='/[012]/soft/' --include='/0/bt/' \
    --include='/[012]/soft/full/' --include='/[012]/soft/full/step*/' \
    --include='/[012]/soft/grad/' --include='/0/*/adaptive/' --include='/0/*/adaptive/step*/' \
    --exclude='*/' --include='*.json' --include='*.pt' --include='*_scores.csv' --exclude='*' \
    -- "$source_dir/$root/" "$root/"
for f in "$root"/logs/{full_?,adaptive_*,grad_?}.log; do
    [[ -f "$f" ]] || continue
    echo "$(basename "$f") $(tail -n 1 "$f" | cut -c1-156)"
done
