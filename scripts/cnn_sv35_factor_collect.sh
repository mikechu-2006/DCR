#!/usr/bin/env bash
# Pull the anonymous run artifacts for only the requested seeds. Never copy
# training records, remote plans, or latest.pt over the local reference files.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=runs/cnn_p4_sv35/factor50
mkdir -p "$out/logs"
hostdir=${1:?Expected user@host:/path/to/checkout}
seeds=${2:-102}
label=${3:-main}
[[ $seeds =~ ^[012]+$ && $label =~ ^[a-zA-Z0-9_-]+$ && "$hostdir" == *:/* ]]
remote=${hostdir%/}/$out/
sync_once() {
    rsync -rt --checksum --timeout=100 -e 'ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3' \
        --exclude='latest.pt' --exclude='job.lock' --exclude='test_scores.csv' \
        --include="/C30/" --include="/C30/A/" --include="/C30/A/[$seeds]/***" \
        --include="/[ABCD]/" --include="/[ABCD]/*/" --include="/[ABCD]/*/[$seeds]/***" \
        --exclude='*' --max-size=6m "$remote" "$out/" || return 1
    rsync -rt --timeout=60 -e 'ssh -o BatchMode=yes -o ConnectTimeout=12' \
        --include='*.log' --include='*.verified.json' --exclude='*' \
        "${remote}logs/" "$out/logs/$label/" || return 1
}

exec 9>"$out/logs/collect.$label.lock"
flock -n 9 || exit 2
for ((i=0; i<240; ++i)); do
    if sync_once; then
        count=$(find "$out" -path "$out/[ABCD]/*/[$seeds]/result.json" -type f | wc -l)
        echo "$(date -Iseconds) $label $count / $((12 * ${#seeds})) branches"
        if [[ $seeds == *1* && -s $out/logs/$label/seed1.verified.json && ! -s $out/validation.seed1.json ]]; then
            python -Bu scripts/cnn_sv35_factor_eval.py --seed 1
        fi
        if ((count == 12 * ${#seeds})); then
            if [[ -s $out/logs/$label/all.verified.json || -s $out/logs/$label/host.verified.json ]]; then
                echo "$(date -Iseconds) $label received verified branches"
                break
            fi
        fi
    else
        echo "$(date -Iseconds) transfer interrupted. Will retry." >&2
    fi
    sleep 180
done
if ((i==240)); then exit 1; fi
touch "$out/logs/$label.complete"
if [[ -e "$out/logs/main.complete" && ( $seeds == 102 || -e "$out/logs/second.complete" ) ]]; then
    exec 8>"$out/logs/eval.lock"
    flock -n 8 || exit 0
    if [[ ! -s $out/validation.json ]]; then
        python -Bu scripts/cnn_sv35_factor_eval.py
    fi
    python -Bu scripts/cnn_sv35_factor_ensemble.py
fi
