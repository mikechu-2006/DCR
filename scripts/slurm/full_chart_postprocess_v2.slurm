#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J fcpost2
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/full_chart_post2_%A_%a.out
#SBATCH -e logs/full_chart_post2_%A_%a.err
#SBATCH --array=0-4
#
# Corrected-pooling postprocess: extract frozen embeddings with segment-local
# judgement coordinates, then fit both readouts (judgement-weighted mean and
# valid-token mean) and the native global vector, under the full val set and
# the clean unseen-val calibration set.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python

case "$SLURM_ARRAY_TASK_ID" in
  0) ARM=d256 ;;
  1) ARM=s256g ;;
  2) ARM=s256l ;;
  3) ARM=s512g ;;
  4) ARM=s512l ;;
  *) echo "bad array id"; exit 2 ;;
esac

ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
CKPT=$ROOT/$ARM/s0/checkpoints/best.pt
OUT=$ROOT/$ARM/s0/post_v2
EMB=$OUT/emb
export EMB
VAL_IDS=data/processed/full_chart_val_unseen_ids.txt
BATCH_SIZE=4
mkdir -p "$OUT" logs
echo "[fcpost2] host=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID arm=$ARM ckpt=$CKPT start=$(date +%F' '%T)"
echo "[fcpost2] ETA: extraction ~5-10 min; 6-8 probes ~10-20 min"

$PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$EMB"   --batch-size "$BATCH_SIZE" --num-workers 8 --device cuda
HAS_ZG=$($PY - <<'PY'
import numpy as np, os
z = np.load(os.environ["EMB"] + "/emb_test.npz")
print("1" if "zg" in z.files else "0")
PY
)

COMMON="--emb-dir $EMB --max-pairs 2000000 --maxiter 100"
for pool in judgement mean; do
  for mode in gaussian bt; do
    P=$OUT/probe/$pool-$mode
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid 1e-4,1e-3       --out-dir "$P" --head mean --pool "$pool" --mode "$mode"
    LAM=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['lam'])"       "$P/metrics.json")
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid "$LAM"       --out-dir "$P-cv" --head mean --pool "$pool" --mode "$mode"       --val-ids "$VAL_IDS"
  done
done
if [ "$HAS_ZG" = "1" ]; then
  for mode in gaussian bt; do
    P=$OUT/probe/global-$mode
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid 1e-4,1e-3       --out-dir "$P" --head global --mode "$mode"
    LAM=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['lam'])"       "$P/metrics.json")
    $PY scripts/fit_linear_probe_full_chart.py $COMMON --lam-grid "$LAM"       --out-dir "$P-cv" --head global --mode "$mode" --val-ids "$VAL_IDS"
  done
fi
$PY scripts/collect_full_chart_probe.py --root "$OUT/probe" --out "$OUT/probe/summary.csv" > "$OUT/probe/summary.txt"
echo "[fcpost2] DONE arm=$ARM $(date +%F' '%T)"
