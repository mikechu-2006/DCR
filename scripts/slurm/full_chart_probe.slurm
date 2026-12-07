#!/bin/bash
#SBATCH -p i64m512u
#SBATCH -J fcprobe
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/full_chart_probe_%j.out
#SBATCH -e logs/full_chart_probe_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
EMB=${EMB_DIR:?set EMB_DIR=.../emb}
OUT=${OUT_DIR:?set OUT_DIR=.../probe}
mkdir -p "$OUT" logs
export EMB_DIR="$EMB"
HAS_ZG=$($PY - <<'PY'
import numpy as np, os
p=os.environ["EMB_DIR"]+"/emb_test.npz"
z=np.load(p)
print("1" if "zg" in z.files else "0")
PY
)
echo "[fcprobe] host=$(hostname) job=${SLURM_JOB_ID:-none} emb=$EMB out=$OUT has_zg=$HAS_ZG start=$(date +%F' '%T)"
echo "[fcprobe] ETA: pair construction + 4 lambda x 2 modes fits; expected 5-20 min CPU"
COMMON="--max-pairs 2000000 --lam-grid 1e-4,1e-3 --maxiter 100"
$PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$OUT/mean_gaussian" --head mean --mode gaussian $COMMON
$PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$OUT/mean_bt" --head mean --mode bt $COMMON
if [ "$HAS_ZG" = "1" ]; then
  $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$OUT/global_gaussian" --head global --mode gaussian $COMMON
  $PY scripts/fit_linear_probe_full_chart.py --emb-dir "$EMB" --out-dir "$OUT/global_bt" --head global --mode bt $COMMON
fi
echo "[fcprobe] DONE $(date +%F' '%T)"
