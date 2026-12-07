#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J radius_cpu
#SBATCH -n 64
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o logs/radius_cpu_%j.out
#SBATCH -e logs/radius_cpu_%j.err
#
# CPU side of the paired S512-L attention-radius experiment.
# STAGE=smoke (new-code sanity), STAGE=gate (round-1 A/B reproduction) or all.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
echo "[radius-cpu] host=$(hostname) job=${SLURM_JOB_ID:-none} stage=${STAGE:-all} start=$(date +%F' '%T)"
bash results/s512l_attention_radius_20261205/run_cpu_probes.sh
