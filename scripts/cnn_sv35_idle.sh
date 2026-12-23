#!/usr/bin/env bash
# Optional extra worker on a shared RTX A4500. Require three minutes of
# consecutive idle checks before every job, including after returning from one.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index required}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
root=runs/cnn_p4_sv35/length
mkdir -p "$root/logs"
exec 7>"$root/logs/idle_$gpu.lock"
flock -n 7 || exit 2
idle=0
end=$((SECONDS+21000))
while (( SECONDS < end )); do
    if [[ $(find "$root" -name test_meta.json | wc -l) -ge 15 ]]; then exit 0; fi
    if compgen -G "$root/logs/*.failed" >/dev/null; then exit 1; fi
    stats=$(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    IFS=', ' read -r free util <<< "$stats"
    if (( free >= 19000 && util <= 2 )); then
        idle=$((idle+1))
    else
        idle=0
    fi
    if (( idle >= 7 )); then
        echo "$(date -Iseconds) GPU $gpu available"
        DCR_ONE_JOB=yes bash scripts/cnn_sv35_queue.sh "$gpu"
        idle=0
    fi
    sleep 30
done
