#!/usr/bin/env bash
# Re-run after a local shutdown. No training is launched here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=runs/cnn_p4_sv35/gap_order/residual90
if [[ ! -s "$out/Residual/to90/2/result.json" || ! -s "$out/Confidence/to90/2/result.json" ]] || [[ $(find "$out" -name result.json | wc -l) -lt 27 ]]; then
    bash scripts/cnn_sv35_residual90_collect.sh
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Bu scripts/cnn_sv35_residual90_eval.py
