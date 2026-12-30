#!/usr/bin/env bash
# Local collector for the second S24 architecture batch.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/gap_order/S24
mkdir -p "$out/logs" "$out/front_post"
exec 9>"$out/logs/front_post_collect.lock"
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
host=10.120.16.27:/data/wenhao/DCR_nocap_20261219.3q4fLVwU
names=(S8-2 C640-2 S8-post C640-post S8-2-post C640-2-post)
sshopt='ssh -J 10.123.4.84 -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3'
prev=-1
for ((i=0;i<480;++i)); do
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
    echo "$(date -Iseconds) post budget endpoints $count/18"
    if (( count!=prev )); then
        if python -Bu scripts/cnn_sv35_front_post_eval.py; then
            prev=$count
        else
            echo 'Incomplete or inconsistent transfer, retry verification next pass'
        fi
    fi
    python -B scripts/cnn_sv35_front_post_status.py
    if [[ $prev == 18 && -s $out/logs/27_post.verified.json ]]; then
        python -B - <<'PY'
import json
from pathlib import Path
root = Path('runs/cnn_p4_sv35/gap_order/S24')
new = ('S8-2', 'C640-2', 'S8-post', 'C640-post', 'S8-2-post', 'C640-2-post')
all_arms = ('H60', 'S8', 'C640', *new)
manifest = json.loads((root/'logs/27_post.verified.json').read_text())
assert len(manifest) == 18
for stage, target in (('warm','10'),('joint','30'),('extension','50'),('budget','90')):
    data = json.loads((root/'front_post'/f'validation.{stage}.json').read_text())
    assert set(data['arms']) == set(all_arms)
    for arm in new:
        for seed in range(3):
            key = f'{arm}/{seed}'
            assert manifest[key][target] == data['proof'][f'{arm}.{seed}']['files']['final.pt']
print('All checkpoints matched. Evaluation complete.')
PY
        exit 0
    fi
    sleep 180
done
exit 1
