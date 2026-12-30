#!/usr/bin/env bash
# Local collector for the P0 local-feature skip-readout batch.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/gap_order/S24
mkdir -p "$out/logs" "$out/front_skip"
exec 9>"$out/logs/front_skip_collect.lock"
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case ${1:-84} in
    27)
        host=10.120.16.27:/data/wenhao/DCR_nocap_20261219.3q4fLVwU
        manifest=27_skip.verified.json
        sshopt='ssh -J 10.123.4.84 -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3'
        ;;
    84)
        host=10.123.4.84:/data2/wenhao/DCR_nocap_20261219.CH3aiubc
        manifest=84_skip.verified.json
        sshopt='ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3'
        ;;
    *)
        echo 'Expected machine 27 or 84' >&2
        exit 2
        ;;
esac
names=(P0-R P0-SKIP6 P0-SKIP456)
prev=-1
for ((i=0;i<720;++i)); do
    for name in "${names[@]}"; do
        rsync -rt --checksum --timeout=90 --max-size=5m -e "$sshopt" \
            --include='*/' --include='config.json' --include='result.json' \
            --include='val_scores.csv' --include='final.pt' --exclude='*' \
            "$host/$out/$name/" "$out/$name/" || echo "Retry $name synchronization on next pass"
    done
    rsync -rt --checksum --timeout=90 --max-size=5m -e "$sshopt" \
        --include='*/' --include='*.log' --include='*.verified.json' --exclude='*' \
        "$host/$out/logs/" "$out/logs/" || echo "Retry log synchronization on next pass"
    count=0
    for name in "${names[@]}"; do
        n=$(find "$out/$name" -path '*/to90/[012]/result.json' 2>/dev/null | wc -l || true)
        count=$((count + n))
    done
    echo "$(date -Iseconds) skip budget endpoints $count/9"
    if (( count!=prev )); then
        if python -Bu scripts/cnn_sv35_front_skip_eval.py; then
            prev=$count
        else
            echo 'Incomplete or inconsistent transfer, retry verification next pass'
        fi
    fi
    python -B scripts/cnn_sv35_front_skip_status.py
    if [[ $prev == 9 && -s $out/logs/$manifest ]]; then
        python -B - "$manifest" <<'PY'
import json
import sys
from pathlib import Path
root = Path('runs/cnn_p4_sv35/gap_order/S24')
new = ('P0-R', 'P0-SKIP6', 'P0-SKIP456')
manifest = json.loads((root / 'logs' / sys.argv[1]).read_text())
assert len(manifest) == 9
for stage, target in (('warm', '10'), ('joint', '30'), ('extension', '50'), ('budget', '90')):
    data = json.loads((root / 'front_skip' / f'validation.{stage}.json').read_text())
    assert set(new) <= set(data['arms'])
    for arm in new:
        for seed in range(3):
            key = f'{arm}/{seed}'
            assert manifest[key][target] == data['proof'][f'{arm}.{seed}']['files']['final.pt']
print('All skip checkpoints matched. Evaluation complete.')
PY
        exit 0
    fi
    sleep 180
done
exit 1
