#!/bin/bash
# Submit round 1 of the E1/E3 implementation plan:
#   * H4c pretraining (8ch + a19d + a20d candidates)
#   * debug canary (attribute trainer + snapshot + score-only plumbing)
#   * Track B: set-P4 5-seed attribute probes + a20shuf negative control
#   * A arm (rank finetune, 8ch) under the neutral "shared" tree
# Writes results/d2v_e1_e3/jobs_round1.json with all ids.
set -euo pipefail
ROOT="/home/mikechu/Documents/Projects/DCR"
HOST="${HPC_USER:-aiaa3111_l01_066}@hpc2login.hpc.hkust-gz.edu.cn"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=25"
cd "$ROOT"
mkdir -p results/d2v_e1_e3
submit() {  # submit <sbatch-args...> -> id
  local out
  out=$($SSH "$HOST" "export PATH=/opt/slurm/bin:\$PATH; cd \$HOME/DCR; sbatch $*" 2>&1)
  echo "$out" >&2
  printf '%s\n' "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+' | tail -1
}
J_SSL=$(submit scripts/slurm/h4c_pretrain.slurm)
[ -n "$J_SSL" ] || { echo "FATAL pretrain submit"; exit 1; }
J_CAN=$(submit scripts/slurm/h4c_canary.slurm)
J_P4=$(submit scripts/slurm/attr_p4_5seed.slurm)
J_SHUF_T=$(submit scripts/slurm/a20shuf_train.slurm)
J_SHUF_E=$(submit --dependency=afterok:$J_SHUF_T scripts/slurm/a20shuf_extract.slurm)
J_SHUF_P=$(submit --dependency=afterok:$J_SHUF_E scripts/slurm/a20shuf_probe.slurm)
J_A=$(submit --export=ALL,ARM=A,SEED=1,ATTR=a20d,TREE_ATTR=shared --dependency=afterok:$J_SSL scripts/slurm/h4c_behavior.slurm)
python3 - "$J_SSL" "$J_CAN" "$J_P4" "$J_SHUF_T" "$J_SHUF_E" "$J_SHUF_P" "$J_A" <<'PY'
import json, sys
keys = ["pretrain", "canary", "p4_5seed", "a20shuf_train", "a20shuf_extract",
        "a20shuf_probe", "behavior_A"]
job = {k: int(v) for k, v in zip(keys, sys.argv[1:]) if v}
job["watch_ids"] = [job[k] for k in ("pretrain", "canary", "p4_5seed",
                                    "a20shuf_train", "a20shuf_extract", "a20shuf_probe")
                    if k in job]
open("results/d2v_e1_e3/jobs_round1.json", "w").write(json.dumps(job, indent=1) + "\n")
print(json.dumps(job, indent=1))
PY
