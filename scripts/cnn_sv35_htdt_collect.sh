#!/usr/bin/env bash
# Fetch this run only. No raw data, plans, optimizer state or legacy runs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/htdt
src=${DCR_HTDT_SOURCE:-10.120.16.27:/data/wenhao/DCR_htdt_20261220.weAfEdtW}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out/remote"
exec 9>"$out/collect.lock"
flock -n 9 || exit 2
while true; do
    rsync -rt --safe-links --delay-updates --timeout=120 --chmod=D700,F600 \
       --include='*/' --include='*.log' --include='final.pt' --include='val_scores.csv' \
       --include='test_scores.csv' --include='config.json' --include='result.json' \
       --include='meta.json' --exclude='*' -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
       -- "$src/runs/cnn_p4_sv35/" "$out/remote/"
    logs=$out/remote/htdt/logs
    if grep -l -E 'Traceback|Exception|CUDA out of memory' "$logs"/*.log; then exit 3; fi
    stages=$(find "$out/remote" -name result.json | wc -l)
    exports=$(find "$out/remote" -name meta.json | wc -l)
    echo "$(date -Iseconds) $stages/12 stages $exports/6 exports"
    if [[ $stages == 12 && $exports == 6 ]]; then break; fi
    [[ ${1:-} == --wait ]] || exit 0
    sleep 180
done
python -Bu scripts/cnn_sv35_htdt_eval.py
digest=$(sha256sum "$out/validation.json")
python -Bu scripts/cnn_sv35_htdt_eval.py --test "${digest%% *}"
