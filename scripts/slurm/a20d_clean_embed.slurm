#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J a20d_clean_base
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o logs/a20d_clean_base_%j.out
#SBATCH -e logs/a20d_clean_base_%j.err
#
# Clean H4c a20d baseline: frozen encoder (no behavior fine-tune), 16 s x 24
# windows, judgement-weighted chart pooling, then the same linear probe.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
CKPT=${CKPT:-$HOME/DCR/runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt}
OUT=${OUT_DIR:-$HOME/DCR/results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/baseline_a20d_h4c_window24}
mkdir -p "$OUT" logs
echo "[a20d-clean] host=$(hostname) job=${SLURM_JOB_ID:-none} ckpt=$CKPT out=$OUT start=$(date +%F' '%T)"
$PY scripts/embed_pretrained_fixed180.py --ckpt "$CKPT" --out-dir "$OUT/emb" --max-windows 24 --batch-charts 8 --device cuda
COMMON="--max-pairs 2000000 --lam-grid 1e-4,1e-3 --maxiter 100"
for mode in gaussian bt; do
  $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$OUT/emb" --out-dir "$OUT/mean_$mode" --head mean --mode $mode $COMMON
done
echo "[a20d-clean] DONE $(date +%F' '%T)"
