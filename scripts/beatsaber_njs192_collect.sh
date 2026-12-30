#!/usr/bin/env bash
# Download the anonymous single-seed run and score it against local validation only.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source_run=${1:?Supply the worker as host:/data/...}
export RSYNC_RSH="${RSYNC_RSH:-ssh -J 10.123.4.84 -o BatchMode=yes -o ConnectTimeout=12}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B scripts/beatsaber_njs192_validate.py --collect "${source_run%/}"
