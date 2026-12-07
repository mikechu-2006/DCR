#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J fcpost
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/full_chart_post_%j.out
#SBATCH -e logs/full_chart_post_%j.err
#
# Extract frozen embeddings from one checkpoint and fit the linear heads.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ARM=${ARM:?set ARM}
CKPT=${CKPT:?set CKPT}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/${ARM}/s0/post}
BATCH_SIZE=${BATCH_SIZE:-4}
mkdir -p "$OUT" logs
echo "[fcpost] host=$(hostname) job=${SLURM_JOB_ID:-none} arm=$ARM ckpt=$CKPT out=$OUT start=$(date +%F' '%T)"
echo "[fcpost] ETA: extraction + 4 linear heads, expected 20-40 min"
$PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$OUT/emb" --batch-size "$BATCH_SIZE" --num-workers 8 --device cuda
export EMB_DIR="$OUT/emb"
HAS_ZG=$($PY - <<'PY'
import numpy as np, os
z=np.load(os.environ["EMB_DIR"]+"/emb_test.npz")
print("1" if "zg" in z.files else "0")
PY
)
COMMON="--max-pairs 2000000 --lam-grid 1e-4,1e-3 --maxiter 100"
$PY scripts/fit_linear_probe_full_chart.py --emb-dir "$OUT/emb" --out-dir "$OUT/probe/mean_gaussian" --head mean --mode gaussian $COMMON
$PY scripts/fit_linear_probe_full_chart.py --emb-dir "$OUT/emb" --out-dir "$OUT/probe/mean_bt" --head mean --mode bt $COMMON
if [ "$HAS_ZG" = "1" ]; then
  $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$OUT/emb" --out-dir "$OUT/probe/global_gaussian" --head global --mode gaussian $COMMON
  $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$OUT/emb" --out-dir "$OUT/probe/global_bt" --head global --mode bt $COMMON
fi
$PY scripts/collect_full_chart_probe.py --root "$OUT/probe" --out "$OUT/probe/summary.csv" > "$OUT/probe/summary.txt"
echo "[fcpost] DONE $(date +%F' '%T)"
