#!/usr/bin/env bash
# Local collector. Keep the original evaluation records on this host.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/size50
mkdir -p "$out/logs"
exec 9>"$out/logs/collect.lock"
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hosts=(10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc 10.120.16.27:/data/wenhao/DCR_nocap_20261219.3q4fLVwU)
prev=-1
for ((i=0;i<960;++i)); do
    for host in "${hosts[@]}"; do
        rsync -rt --checksum --timeout=90 --max-size=5m \
            -e 'ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3' \
            --exclude='/A-*' --exclude='/logs/A-*' --include='*/' --include='*.log' --include='*.verified.json' --include='config.json' \
            --include='result.json' --include='val_scores.csv' --include='final.pt' --exclude='*' \
            "$host/$out/" "$out/" || echo "Retry synchronization on next pass"
    done
    count=$(find "$out" -path '*/H-*/bt/[012]/result.json' | wc -l)
    echo "$(date -Iseconds) new endpoints $count/12"
    if (( count!=prev )); then
        if python -Bu scripts/cnn_sv35_size_eval.py; then
            prev=$count
        else
            echo 'Incomplete or inconsistent transfer, retry verification next pass'
        fi
    fi
    python -B scripts/cnn_sv35_size_status.py
    if [[ $prev == 12 && -s $out/logs/main.verified.json && -s $out/logs/second.verified.json ]]; then
        python -B - <<'PY'
import json
from pathlib import Path
root=Path('runs/cnn_p4_sv35/size50')
data=json.loads((root/'validation.json').read_text())
assert data['complete'] and len(data['audit'])==15 and len(data['contrasts'])==20
merged={}
for name in ('main','second'):
    merged.update(json.loads((root/'logs'/(name+'.verified.json')).read_text()))
assert len(merged)==12
for key,files in merged.items():
    assert [files[k] for k in ('10','30','50')]==[r['files']['final.pt'] for r in data['audit'][key]]
print('All checkpoints matched. Evaluation complete.')
PY
        exit 0
    fi
    sleep 180
done
exit 1
