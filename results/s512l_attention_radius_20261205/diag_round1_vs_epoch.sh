#!/bin/bash
# Diagnose why the BD3z-over-B increment (round-1, old step 9307) is absent on the new paired checkpoints.
# Control A: rerun the fixed matrix pipeline on the OLD post_v2 embeddings (does the -0.004 reproduce?).
# Control B: fit the same readouts on the NEW runs at epoch 5 (closer to old 3-epoch state) vs epoch 8.
set -uo pipefail
cd /home/mikechu/Documents/Projects/DCR
D=/tmp/raddiag
O=results/s512l_attention_radius_20261205/diag
mkdir -p $O
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet

echo '[diag] matrix on OLD post_v2 (legacy mode)'
python3 scripts/fit_radius_readout_matrix.py --legacy-emb-dir $D/old --out-dir $O/matrix_old \
  --arms A,B,BD3,BD3z --threads 6 --max-pairs 2000000 --seeds 0,1,2 \
  --legacy-check-round1 > $O/matrix_old.log 2>&1
echo "[diag] legacy rc=$?"

echo '[diag] matrix on NEW embeddings ep05'
python3 scripts/fit_radius_readout_matrix.py --emb-root $D/newroot --radii l128,l512 --epochs ep05 \
  --arms A,B,BD3z --out-dir $O/matrix_ep05 --threads 6 --max-pairs 2000000 --seeds 0,1,2 \
  > $O/matrix_ep05.log 2>&1
echo "[diag] ep05 rc=$?"

M=$O/matrix_old/legacy/ep00
E=$O/matrix_ep05
run_bs() {
  local name=$1 ref=$2; shift 2
  python3 scripts/paired_bootstrap_scores.py --split-table $SPLIT --ref "$ref" --reps 2000 --out $O/$name.json "$@" > $O/$name.log 2>&1
  echo "[diag] bootstrap $name rc=$?"
}
run_bs old_BD3z_minus_B B \
  --score B=$M/B/ensemble/scores_val.parquet,$M/B/ensemble/scores_test.parquet \
  --score BD3z=$M/BD3z/ensemble/scores_val.parquet,$M/BD3z/ensemble/scores_test.parquet
run_bs old_BD3_minus_B B \
  --score B=$M/B/ensemble/scores_val.parquet,$M/B/ensemble/scores_test.parquet \
  --score BD3=$M/BD3/ensemble/scores_val.parquet,$M/BD3/ensemble/scores_test.parquet
run_bs ep05_l128_BD3z_minus_B B \
  --score B=$E/l128/ep05/B/ensemble/scores_val.parquet,$E/l128/ep05/B/ensemble/scores_test.parquet \
  --score BD3z=$E/l128/ep05/BD3z/ensemble/scores_val.parquet,$E/l128/ep05/BD3z/ensemble/scores_test.parquet
run_bs ep05_l512_BD3z_minus_B B \
  --score B=$E/l512/ep05/B/ensemble/scores_val.parquet,$E/l512/ep05/B/ensemble/scores_test.parquet \
  --score BD3z=$E/l512/ep05/BD3z/ensemble/scores_val.parquet,$E/l512/ep05/BD3z/ensemble/scores_test.parquet
run_bs ep05_main_B l128 \
  --score l128=$E/l128/ep05/B/ensemble/scores_val.parquet,$E/l128/ep05/B/ensemble/scores_test.parquet \
  --score l512=$E/l512/ep05/B/ensemble/scores_val.parquet,$E/l512/ep05/B/ensemble/scores_test.parquet
run_bs ep05_main_BD3z l128 \
  --score l128=$E/l128/ep05/BD3z/ensemble/scores_val.parquet,$E/l128/ep05/BD3z/ensemble/scores_test.parquet \
  --score l512=$E/l512/ep05/BD3z/ensemble/scores_val.parquet,$E/l512/ep05/BD3z/ensemble/scores_test.parquet

echo '[diag] summary'
python3 - <<'PY'
import json, glob, os
O='results/s512l_attention_radius_20261205/diag'
for p in sorted(glob.glob(O+'/*.json')):
    n=os.path.basename(p)[:-5]
    try:
        d=json.load(open(p)); a=list(d['arms'].keys())
        if len(a)==2:
            r=d['arms']
            print(n, 'test_record', {k: round(r[k]['test']['record_nll'],6) for k in a})
    except Exception as e:
        print(n, 'ERR', e)
print('DONE')
PY
