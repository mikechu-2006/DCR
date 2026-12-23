#!/usr/bin/env bash
# Submit the validation-only 100k, 96-channel CNN P4 comparison from the repo root.
set -euo pipefail
umask 077
if [[ "${1:-}" == --dry-run ]]; then
    preview=1
elif (( $# == 0 )); then
    preview=0
else
    echo "Usage: bash $0 [--dry-run]" >&2
    exit 2
fi
out="${DCR_CNN_DIR:-runs/cnn_p4}"
cache="${DCR_CNN_CACHE:-runs/cnn_p4/cache}"
py="${DCR_PYTHON:-$HOME/.conda/envs/DCR211/bin/python}"
export DCR_CNN_DIR="$out" DCR_CNN_CACHE="$cache" DCR_PYTHON="$py"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
script=scripts/slurm/cnn_history.slurm

submit_cnn_job() {
    local label="$1"
    shift
    if (( preview )); then
        printf '%q ' sbatch --parsable -J "$label" "$@" >&2
        printf '\n' >&2
        printf '%s' "$label"
    else
        sbatch --parsable -J "$label" "$@"
    fi
}

if (( !preview )); then
    mkdir -p logs "$out/explore"
    test -x "$py"
    test -r data/processed/cnn_p4_fixed180_a995_s1.parquet
    test -r manifests/cnn_p4_fixed180_a995_s1.json
    test -r manifests/report_charts.csv.gz
    test -d data/osu_cache
fi

gpu=(-p emergency_gpu --gres=gpu:a800:1 --cpus-per-task=4 --mem=24G)
prep=$(submit_cnn_job p4-cache -p i64m512u --cpus-per-task=8 --mem=20G -t 00:20:00 \
    -o 'logs/%x-%j.out' --wrap='"$DCR_PYTHON" -B -m dcr.cnn_history_data --workers 8 --cache-dir "$DCR_CNN_CACHE"')
bench=$(submit_cnn_job p4-check "${gpu[@]}" --dependency="afterok:$prep" -t 00:10:00 \
    "$script" check-local)
# One seed's alternatives can start as soon as its own reference is complete.
done_ids=()
for seed in 0 1 2; do
    ref=$(submit_cnn_job "p4-s$seed-ref" "${gpu[@]}" --dependency="afterok:$bench" \
        -t 00:18:00 "$script" train "$seed" warm A)
    alt=$(submit_cnn_job "p4-s$seed-alt" "${gpu[@]}" --dependency="afterok:$ref" \
        --array=0-2%1 -t 00:18:00 -o 'logs/%x-%A_%a.out' "$script" pool-array "$seed")
    done_ids+=("$alt")
    echo "seed $seed  reference $ref  alternatives $alt" >&2
done
dependency=$(IFS=:; echo "${done_ids[*]}")
summary=$(submit_cnn_job p4-summary -p i64m512u --cpus-per-task=2 --mem=8G -t 00:10:00 \
    --dependency="afterok:$dependency" -o 'logs/%x-%j.out' \
    --wrap='"$DCR_PYTHON" -B scripts/cnn_history_pilots.py --run-dir "$DCR_CNN_DIR" --output "$DCR_CNN_DIR/explore/pilots.json"')
echo "cache $prep  benchmark $bench  validation $summary"
