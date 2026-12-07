#!/bin/bash
# Remote CPU diagnostics on lenovo-05 (/data2/wenhao):
#  1) replay round-1 readouts (A/B/BD3/BD3z/D3/D3z) on the OLD step-9307 post_v2 embeddings;
#  2) fit the same arms on the NEW paired runs at ep05 (5 epochs) and ep08 (8 epochs, main);
#  3) paired-bootstrap deltas for BD3z-B, D3-A, D3z-A and the l512-l128 main contrasts.
# Resource guard: use at most half of the measured idle cores (cap 48).
set -uo pipefail
cd /data2/wenhao/radius_work
PY=/data2/wenhao/DCR/.venv/bin/python
mkdir -p diag
NPROC=$(nproc)
IDLE=$($PY idle_check.py)
N=$($PY -c "n=$NPROC; idle=$IDLE; print(max(1, int(n*idle/100.0)//2))")
[ "$N" -gt 48 ] && N=48
if [ "$N" -lt 8 ]; then echo "[remote] idle_pct=$IDLE allowed=$N <8 -> abort"; echo ABORT > diag/FAIL; exit 1; fi
echo "[remote] host=$(hostname) nproc=$NPROC idle_pct=$IDLE threads=$N start=$(date +%F_%T)"
export OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
SPLIT=data/step1_h4c_fixed180_a995_split.parquet

echo '[remote] 1/3 OLD post_v2 matrix A,B,BD3,BD3z,D3,D3z'
$PY scripts/fit_radius_readout_matrix.py --legacy-emb-dir data/old --out-dir diag/matrix_old \
  --split-table $SPLIT --arms A,B,BD3,BD3z,D3,D3z --threads $N --max-pairs 2000000 --seeds 0,1,2 \
  --legacy-check-round1 > diag/matrix_old.log 2>&1
echo "[remote] old rc=$? $(date +%T)"

echo '[remote] 2/3 NEW ep05 matrix A,B,BD3z,D3,D3z'
$PY scripts/fit_radius_readout_matrix.py --emb-root data/newroot --radii l128,l512 --epochs ep05 \
  --split-table $SPLIT --arms A,B,BD3z,D3,D3z --out-dir diag/matrix_ep05 --threads $N \
  --max-pairs 2000000 --seeds 0,1,2 > diag/matrix_ep05.log 2>&1
echo "[remote] ep05 rc=$? $(date +%T)"

echo '[remote] 3/3 NEW ep08 extra matrix A,D3,D3z'
$PY scripts/fit_radius_readout_matrix.py --emb-root data/newroot --radii l128,l512 --epochs ep08 \
  --split-table $SPLIT --arms A,D3,D3z --out-dir diag/matrix_ep08_extra --threads $N \
  --max-pairs 2000000 --seeds 0,1,2 > diag/matrix_ep08_extra.log 2>&1
echo "[remote] ep08extra rc=$? $(date +%T)"

M=diag/matrix_old/legacy/ep00
E5=diag/matrix_ep05
E8=diag/matrix_ep08_extra
run_bs() {
  local name=$1 ref=$2; shift 2
  $PY scripts/paired_bootstrap_scores.py --split-table $SPLIT --ref "$ref" --reps 2000 --out diag/$name.json "$@" > diag/$name.log 2>&1
  echo "[remote] bs $name rc=$?"
}
run_bs old_BD3z_minus_B B \
  --score B=$M/B/ensemble/scores_val.parquet,$M/B/ensemble/scores_test.parquet \
  --score BD3z=$M/BD3z/ensemble/scores_val.parquet,$M/BD3z/ensemble/scores_test.parquet
run_bs old_D3_minus_A A \
  --score A=$M/A/scores_val.parquet,$M/A/scores_test.parquet \
  --score D3=$M/D3/ensemble/scores_val.parquet,$M/D3/ensemble/scores_test.parquet
run_bs old_D3z_minus_A A \
  --score A=$M/A/scores_val.parquet,$M/A/scores_test.parquet \
  --score D3z=$M/D3z/ensemble/scores_val.parquet,$M/D3z/ensemble/scores_test.parquet
for R in l128 l512; do
  run_bs ep05_${R}_BD3z_minus_B B \
    --score B=$E5/$R/ep05/B/ensemble/scores_val.parquet,$E5/$R/ep05/B/ensemble/scores_test.parquet \
    --score BD3z=$E5/$R/ep05/BD3z/ensemble/scores_val.parquet,$E5/$R/ep05/BD3z/ensemble/scores_test.parquet
  run_bs ep05_${R}_D3_minus_A A \
    --score A=$E5/$R/ep05/A/scores_val.parquet,$E5/$R/ep05/A/scores_test.parquet \
    --score D3=$E5/$R/ep05/D3/ensemble/scores_val.parquet,$E5/$R/ep05/D3/ensemble/scores_test.parquet
  run_bs ep05_${R}_D3z_minus_A A \
    --score A=$E5/$R/ep05/A/scores_val.parquet,$E5/$R/ep05/A/scores_test.parquet \
    --score D3z=$E5/$R/ep05/D3z/ensemble/scores_val.parquet,$E5/$R/ep05/D3z/ensemble/scores_test.parquet
  run_bs ep08_${R}_D3_minus_A A \
    --score A=$E8/$R/ep08/A/scores_val.parquet,$E8/$R/ep08/A/scores_test.parquet \
    --score D3=$E8/$R/ep08/D3/ensemble/scores_val.parquet,$E8/$R/ep08/D3/ensemble/scores_test.parquet
done
for ARM in B D3 D3z; do
  run_bs ep05_main_$ARM l128 \
    --score l128=$E5/l128/ep05/$ARM/ensemble/scores_val.parquet,$E5/l128/ep05/$ARM/ensemble/scores_test.parquet \
    --score l512=$E5/l512/ep05/$ARM/ensemble/scores_val.parquet,$E5/l512/ep05/$ARM/ensemble/scores_test.parquet
done
for ARM in D3 D3z; do
  run_bs ep08_main_$ARM l128 \
    --score l128=$E8/l128/ep08/$ARM/ensemble/scores_val.parquet,$E8/l128/ep08/$ARM/ensemble/scores_test.parquet \
    --score l512=$E8/l512/ep08/$ARM/ensemble/scores_val.parquet,$E8/l512/ep08/$ARM/ensemble/scores_test.parquet
done

$PY diag_summary.py
echo "[remote] DONE $(date +'%F %T')"
date +'%F %T' > diag/DONE
