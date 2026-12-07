#!/bin/bash
#SBATCH -p emergency_cpu
#SBATCH -J fc_d3
#SBATCH -n 32
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/full_chart_d3_%j.out
#SBATCH -e logs/full_chart_d3_%j.err
#
# D3 (MLP global residual), BL (B + linear global), BD3 (B + MLP global),
# plus zmean / shuffled / random controls.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
mkdir -p "$ROOT/s512l/s0/readout_arms/D3" logs
echo "[fc_d3] host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date +%F' '%T)"
echo "[fc_d3] ETA: 17 MLP trainings (D3/BL/BD3 x3 seeds + controls), expect 25-50 min on 32 cores"
$PY scripts/fit_readout_d3.py \
  --emb-dir "$ROOT/s512l/s0/post_v2/emb" \
  --arms-dir "$ROOT/s512l/s0/readout_arms" \
  --out-dir "$ROOT/s512l/s0/readout_arms/D3" \
  --arms D3,BL,BD3,D3z,BD3z,D3shuf,D3rand \
  --seeds 0,1,2 --max-pairs 2000000 --epochs 40 --patience 6 \
  --batch-pairs 8192 --lr 1e-3 --wd 1e-4 --threads 32
echo "[fc_d3] DONE $(date +%F' '%T)"
