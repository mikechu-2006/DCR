#!/usr/bin/env bash
# Order-variance test: does swapping pool/MLP change the variance across MLP inits?
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/e3_e4/headvar
export PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$R/logs" "$R/steps"
run_step() {
  local name="$1"; shift
  if [ -f "$R/steps/$name.done" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name $(date +%F' '%T)"
  "$P" "$@" > "$R/logs/$name.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[fail] $name rc=$rc"; tail -25 "$R/logs/$name.log"; exit $rc; fi
  date +%F' '%T > "$R/steps/$name.done"
  echo "[done] $name $(date +%F' '%T)"
}
COMMON="--token-dir $R/token_l128ep05 --emb-dir $R/emb/l128/ep05 --matrix-root $R/matrix_ep05_ref --unit l128/ep05 --split-table data/processed/step1_h4c_fixed180_a995_split.parquet --epochs 40 --patience 6 --batch-pairs 8192 --device cuda --threads 8"
run_step token_extract_l128ep05 scripts/extract_full_chart_token_states.py --ckpt "$R/ckpt_l128_ep05/epoch04.pt" --out-dir "$R/token_l128ep05" --batch-size 8 --num-workers 3 --device cuda --dtype fp16
# primary factorial: fixed pair order, varying init (0..7)
run_step order_var_pool_dinit scripts/fit_pool_mlp_swap.py $COMMON --out-dir "$R/order_var_pool" --arms pool_mlp --seeds 0,1,2,3,4,5,6,7 --fixed-pair-seed 0
run_step order_var_token_dinit scripts/fit_pool_mlp_swap.py $COMMON --out-dir "$R/order_var_token" --arms mlp_pool --seeds 0,1,2,3,4,5,6,7 --fixed-pair-seed 0
# secondary: combined init+order
run_step order_var_pool_comb scripts/fit_pool_mlp_swap.py $COMMON --out-dir "$R/order_var_pool_comb" --arms pool_mlp --seeds 0,1,2,3,4,5,6,7
run_step order_var_token_comb scripts/fit_pool_mlp_swap.py $COMMON --out-dir "$R/order_var_token_comb" --arms mlp_pool --seeds 0,1,2,3,4,5,6,7
echo "ORDER_VARIANCE_DONE $(date +%F' '%T)"
