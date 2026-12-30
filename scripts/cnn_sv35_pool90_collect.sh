#!/usr/bin/env bash
# One-way pull of the anonymous ablation arms. Repeat for later endpoints.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/gap_order/S24
host=10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc
mkdir -p "$out/logs"
filters=()
for arm in PoolMean PoolTop10 Last12; do
    filters+=(--include="/$arm/" --include="/$arm/**/")
    for file in config.json result.json val_scores.csv final.pt; do
        filters+=(--include="/$arm/**/$file")
    done
done
rsync -rt --checksum --timeout=120 --max-size=5m -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
    "${filters[@]}" --include='/logs/' --include='/logs/last12/' \
    --include='/logs/last12.log' --include='/logs/last12/*.log' --include='/logs/last12/pool90.verified.json' \
    --include='/logs/pool90.log' --include='/logs/pool90.verified.json' --include='/logs/Pool*.log' \
    --exclude='*' "$host/$out/" "$out/"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B scripts/cnn_sv35_pool90_eval.py
