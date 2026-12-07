#!/bin/bash
# Submit round 2: B/C/D behaviour arms for the selected ATTR, the frozen
# content Linear arm, and refresh the A symlinks into the ATTR tree.
# usage: ATTR=a19d|a20d bash scripts/hpc_e1e3_submit_round2.sh
set -euo pipefail
ROOT="/home/mikechu/Documents/Projects/DCR"
HOST="${HPC_USER:-aiaa3111_l01_066}@hpc2login.hpc.hkust-gz.edu.cn"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=25"
ATTR="${ATTR:?set ATTR=a19d|a20d}"
cd "$ROOT"
mkdir -p results/d2v_e1_e3
submit() {
  local out
  out=$($SSH "$HOST" "export PATH=/opt/slurm/bin:\$PATH; cd \$HOME/DCR; sbatch $*" 2>&1)
  echo "$out" >&2
  printf '%s\n' "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+' | tail -1
}
# A runs in shared/; expose it inside the ATTR tree via symlinks.
$SSH "$HOST" "cd \$HOME/DCR; mkdir -p runs/d2v_e1_e3/h4c/$ATTR/300k runs/d2v_e1_e3/h4c/$ATTR/1m; \
  ln -sfn ../../shared/300k/A runs/d2v_e1_e3/h4c/$ATTR/300k/A; \
  ln -sfn ../../shared/1m/A runs/d2v_e1_e3/h4c/$ATTR/1m/A"
J_B=$(submit --export=ALL,ARM=B,SEED=1,ATTR=$ATTR scripts/slurm/h4c_behavior.slurm)
J_C=$(submit --export=ALL,ARM=C,SEED=1,ATTR=$ATTR scripts/slurm/h4c_behavior.slurm)
J_D=$(submit --export=ALL,ARM=D,SEED=1,ATTR=$ATTR scripts/slurm/h4c_behavior.slurm)
# Reuse an already-submitted Linear job when given (avoids concurrent writes
# to the same content table); otherwise submit it now.
if [ -n "${LINEAR_JOB:-}" ]; then
  J_LIN="${LINEAR_JOB}"
  echo "reuse linear job $J_LIN" >&2
else
  J_LIN=$(submit --export=ALL,ATTR=$ATTR,SEED=1 scripts/slurm/h4c_linear.slurm)
fi
# Two debug eval steps per budget: first create eval_*.json (bootstrap 0, no
# pairs), then reuse them and compute paired deltas (bootstrap 2000).
J_E1A=$(submit --dependency=afterok:$J_B:$J_C:$J_D:$J_LIN --export=ALL,ATTR=$ATTR,BUDGET=1m,SEED=1,ARMS_OVERRIDE=A,B,C,D,Linear,PAIRS_OVERRIDE=none,BOOTSTRAP=0 scripts/slurm/h4c_eval.slurm)
J_E2A=$(submit --dependency=afterok:$J_E1A --export=ALL,ATTR=$ATTR,BUDGET=1m,SEED=1,ARMS_OVERRIDE=A,B,C,D,Linear,PAIRS_OVERRIDE=D:C,C:B,C:A,D:A,C:Linear,D:Linear,BOOTSTRAP=2000,REUSE=1 scripts/slurm/h4c_eval.slurm)
J_E1B=$(submit --dependency=afterok:$J_B:$J_C:$J_D --export=ALL,ATTR=$ATTR,BUDGET=300k,SEED=1,ARMS_OVERRIDE=A,B,C,D,PAIRS_OVERRIDE=none,BOOTSTRAP=0 scripts/slurm/h4c_eval.slurm)
J_E2B=$(submit --dependency=afterok:$J_E1B --export=ALL,ATTR=$ATTR,BUDGET=300k,SEED=1,ARMS_OVERRIDE=A,B,C,D,PAIRS_OVERRIDE=D:C,C:B,C:A,D:A,BOOTSTRAP=2000,REUSE=1 scripts/slurm/h4c_eval.slurm)
python3 - "$ATTR" "$J_B" "$J_C" "$J_D" "$J_LIN" "$J_E1A" "$J_E2A" "$J_E1B" "$J_E2B" <<'PY'
import json, sys
attr, *ids = sys.argv[1:]
keys = ["behavior_B", "behavior_C", "behavior_D", "linear",
        "eval_e1_1m", "eval_e2_1m", "eval_e1_300k", "eval_e2_300k"]
job = {k: int(v) for k, v in zip(keys, ids) if v}
job["attr"] = attr
job["watch_ids"] = [job[k] for k in (
    "behavior_B", "behavior_C", "behavior_D", "linear",
    "eval_e1_1m", "eval_e2_1m", "eval_e1_300k", "eval_e2_300k") if k in job]
open("results/d2v_e1_e3/jobs_round2.json", "w").write(json.dumps(job, indent=1) + "\n")
print(json.dumps(job, indent=1))
PY
