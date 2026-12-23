#!/usr/bin/env bash
# Start one worker per chosen GPU, for example: bash scripts/cnn_sv35_queue.sh 0
# Resume after interruption by restarting the worker. To retry a failed job,
# move its logs/<seed>_<arm>.failed aside after fixing the cause.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
gpu="${1:?GPU index required}"
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
python="${DCR_PYTHON:-$HOME/DCR/.venv/bin/python}"
root=runs/cnn_p4_sv35/length
logs="$root/logs"
mkdir -p "$logs"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 2
export CUDA_VISIBLE_DEVICES
exec 9>"$logs/$CUDA_VISIBLE_DEVICES.lock"
flock -n 9 || exit 2
exec >>"$logs/worker_$gpu.log" 2>&1

log() { echo "$(date -Iseconds) GPU $gpu $*"; }
log "started $CUDA_VISIBLE_DEVICES"
while true; do
    pending=0
    failed=0
    started=0
    for seed in 0 1 2; do
        warm="$root/$seed/S/warm/result.json"
        for arm in S H60 R60 M L XL; do
            output="$root/$seed/$arm/test_meta.json"
            if [[ "$arm" == S ]]; then output="$warm"; fi
            flag="$logs/${seed}_$arm"
            if [[ -s "$output" ]]; then continue; fi
            if [[ -f "$flag.failed" ]]; then failed=1; continue; fi
            if [[ "$arm" == H60 || "$arm" == R60 ]] && [[ ! -s "$warm" ]]; then
                # A failed S blocks just this seed's hybrids. Other jobs can proceed.
                if [[ -f "$logs/${seed}_S.failed" ]]; then failed=1; else pending=1; fi
                continue
            fi
            pending=1
            exec 8>"$flag.lock"
            if ! flock -n 8; then continue; fi
            if [[ -s "$output" || -f "$flag.failed" ]]; then flock -u 8; continue; fi
            stats=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
                --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
            IFS=', ' read -r free util <<< "$stats"
            if [[ ! "$free" =~ ^[0-9]+$ || ! "$util" =~ ^[0-9]+$ ]] ||
                    (( free < 11000 || util > 10 )); then
                flock -u 8
                log "waiting for idle GPU"
                break 2
            fi
            log "starting seed=$seed arm=$arm"
            started=1
            status=0
            nice -n 5 "$python" -B scripts/cnn_sv35_train.py --seed "$seed" --arm "$arm" \
                >>"$flag.log" 2>&1 || status=$?
            if (( status == 0 )) && [[ -s "$output" ]]; then
                log "finished seed=$seed arm=$arm"
            else
                log "failed seed=$seed arm=$arm exit=$status expected=$output" | tee "$flag.failed"
            fi
            flock -u 8
            if [[ "${DCR_ONE_JOB:-no}" == yes ]]; then exit "$status"; fi
            # Revisit the top of the queue immediately in case S just finished.
            break 2
        done
    done
    if (( ! pending )); then
        log "queue finished failed=$failed"
        exit "$failed"
    fi
    if (( ! started )); then sleep "${DCR_QUEUE_POLL_SECONDS:-30}"; fi
done
