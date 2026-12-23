#!/usr/bin/env bash
# Fetch only our published validation artifacts, model weights and training logs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:?host:/path/to/DCR}"
[[ "$src" == *:/* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/raster
mkdir -p "$root"
exec 9>"$root/fetch.lock"
flock -n 9 || exit 2
rsync -rt --safe-links --timeout=90 --chmod=D700,F600 \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
    --include='*/' --include='*.log' --include='val_scores.csv' \
    --include='final.pt' --include='result.json' --exclude='*' \
    -- "${src%/}/$root/" "$root/"
tail -n 2 "$root"/logs/gpu*.log "$root"/*/*/train.log
python="${DCR_PYTHON:-python}"
if ! command -v "$python" >/dev/null && [[ -x "$HOME/anaconda3/bin/python" ]]; then
    python="$HOME/anaconda3/bin/python"
fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$python" -B scripts/cnn_sv35_raster_summary.py
