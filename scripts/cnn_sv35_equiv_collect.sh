#!/usr/bin/env bash
# Pull only the paired experiments. Do not read any private replay material.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
src="${1:-10.120.16.27:/data/wenhao/DCR_equiv_20261218.QqqJtBVr}"
[[ "$src" == *:/* && "$src" != -* ]] || exit 2
root=runs/cnn_p4_sv35/equiv
mkdir -p "$root"
exec 9>"$root/fetch.lock"
flock -n 9 || exit 2
rsync -rt --safe-links --timeout=90 --chmod=D700,F600 \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
    --include='*/' --include='*.log' --include='val_scores.csv' \
    --include='final.pt' --include='result.json' --exclude='*' \
    -- "${src%/}/$root/" "$root/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python="${DCR_PYTHON:-python}"
if ! command -v "$python" >/dev/null; then python="$HOME/anaconda3/bin/python"; fi
"$python" -B scripts/cnn_sv35_equiv_summary.py --json > "$root/summary.tmp"
mv "$root/summary.tmp" "$root/summary.json"
"$python" -B -c 'import json,sys; from scripts.cnn_sv35_equiv_summary import display; display(json.load(open(sys.argv[1])))' "$root/summary.json"
