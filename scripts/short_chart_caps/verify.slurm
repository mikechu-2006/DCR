#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J fccapaudit
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/fccapaudit_%j.out
#SBATCH -e logs/fccapaudit_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
$HOME/.conda/envs/DCR/bin/python scripts/short_chart_caps/verify.py --run results/short_chart_caps_210_60_20261205 --ref results/long_chart_uncapped_20261204/split_tokens --cap "$CAP"
