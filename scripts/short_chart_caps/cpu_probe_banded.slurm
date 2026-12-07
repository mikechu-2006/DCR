#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J fccpuband
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH -t 00:20:00
#SBATCH -o logs/fccpuband_%j.out
#SBATCH -e logs/fccpuband_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=24
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
$HOME/.conda/envs/DCR/bin/python scripts/short_chart_caps/cpu_probe_banded.py
