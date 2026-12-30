#!/usr/bin/env bash
# Copy only this pilot's run artifacts. All reference labels remain local.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source_run=${1:?Supply the training host and its pilot directory as host:path}
target=runs/beatsaber/seed0
mkdir -p "$target"
rsync -rt --checksum -e "${RSYNC_RSH:-ssh -o BatchMode=yes -o ConnectTimeout=12}" \
    --include='run/' --include='run/config.json' --include='run/stages.jsonl' \
    --include='run/val_*.npz' --include='run/latest.pt' --include='pilot.log' \
    --exclude='*' "${source_run%/}/" "$target/"
tail -6 "$target/pilot.log" | cut -c1-210
python -B scripts/beatsaber_validate.py --folder "$target/run"
