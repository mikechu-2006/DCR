#!/usr/bin/env bash
# Sequential worker on a single available card, only start when compute is idle.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=runs/cnn_p4_sv35/seeds/batch
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9 || exit 2
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
log(){ echo "$(date -Iseconds) $*"; }
for task in {0,1,2}/large {0,1,2}/scaled {0,1,2}/balanced; do
    [[ -s "$root/$task/result.json" ]] && continue
    idle=0
    for i in {1..250}; do
        gpu=""
        while read -r idx free util; do
            if (( free>=8500 && util<10 )); then gpu="$idx"; break; fi
        done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits|tr -d ,|sort -rn -k2)
        if [[ -n "$gpu" && "$gpu" == "${prev:-}" ]]; then idle=$((idle+1)); else idle=0; fi
        if (( idle>=2 )); then break; fi
        prev="$gpu"
        sleep 12
    done
    if (( idle<2 )); then log "unavailable"; exit 1; fi
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
    log "start $task GPU $gpu"
    nice -n 10 "$python" -B scripts/cnn_sv35_seed_batch.py "${task%/*}" "${task#*/}" || {
        log "failed $task"; exit 1
    }
done
log "finished"
