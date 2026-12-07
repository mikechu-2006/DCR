#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J radius
#SBATCH -N1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/radius_wait_%x_%j.out
#SBATCH -e logs/radius_wait_%x_%j.err
#
# Placeholder GPU slot for the S512-L attention-radius paired experiment.
# It waits for results/s512l_attention_radius_20261205/CODE_READY (created after
# the code is synced and smoke-tested), then execs the per-arm pipeline.
# ROLE must be l128 or l512.
set -euo pipefail
cd "$HOME/DCR"
R=results/s512l_attention_radius_20261205
mkdir -p "$R" logs
echo "[wait] host=$(hostname) job=${SLURM_JOB_ID} role=${ROLE:-unset} start=$(date +%F' '%T)"
for i in $(seq 1 540); do
  if [ -f "$R/ABORT" ]; then echo "[wait] ABORT requested"; exit 1; fi
  if [ -f "$R/CODE_READY" ]; then break; fi
  sleep 60
done
if [ ! -f "$R/CODE_READY" ]; then echo "[wait] CODE_READY absent after wait"; exit 2; fi
echo "[wait] code ready, launching $(date +%F' '%T)"
exec bash "$R/run_gpu_arm.sh"
