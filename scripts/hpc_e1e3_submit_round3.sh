#!/bin/bash
# Round 3: conditional placebo + s2-s5 C/D replication for the selected ATTR.
# usage: ATTR=a19d|a20d bash scripts/hpc_e1e3_submit_round3.sh [--placebo] [--multiseed]
# Default: both.  Jobs are scored in-job; eval jobs are submitted separately.
set -euo pipefail
ROOT="/home/mikechu/Documents/Projects/DCR"
HOST="${HPC_USER:-aiaa3111_l01_066}@hpc2login.hpc.hkust-gz.edu.cn"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=25"
ATTR="${ATTR:?set ATTR=a19d|a20d}"
DO_PLACEBO=0; DO_MS=0
for a in "$@"; do case "$a" in --placebo) DO_PLACEBO=1 ;; --multiseed) DO_MS=1 ;; esac; done
[ $DO_PLACEBO -eq 1 ] || [ $DO_MS -eq 1 ] || { DO_PLACEBO=1; DO_MS=1; }
cd "$ROOT"; mkdir -p results/d2v_e1_e3
submit() {
  local out
  out=$($SSH "$HOST" "export PATH=/opt/slurm/bin:\$PATH; cd \$HOME/DCR; sbatch $*" 2>&1)
  echo "$out" >&2
  printf '%s\n' "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+' | tail -1
}
J=()
if [ $DO_PLACEBO -eq 1 ]; then
  id=$(submit --export=ALL,ARM=D,SEED=1,ATTR=$ATTR,RUN_NAME=Dplacebo,TEACHER_SIG=results/d2v_e1_e3/teacher/s1/signature_placebo.parquet scripts/slurm/h4c_behavior.slurm)
  J+=("placebo:$id")
fi
if [ $DO_MS -eq 1 ]; then
  for SEED in 2 3 4 5; do
    for ARM in C D; do
      id=$(submit --export=ALL,ARM=$ARM,SEED=$SEED,ATTR=$ATTR scripts/slurm/h4c_behavior.slurm)
      J+=("ms_$ARM$SEED:$id")
    done
  done
fi
{
  echo "{"
  echo " \"attr\": \"$ATTR\","
  echo " \"jobs\": ["
  first=1
  for kv in "${J[@]}"; do
    k=${kv%%:*}; v=${kv##*:}
    [ $first -eq 1 ] || echo ","
    first=0
    printf '  {"key": "%s", "job": %s}' "$k" "$v"
  done
  echo ""
  echo " ]"
  echo "}"
} > results/d2v_e1_e3/jobs_round3.json
cat results/d2v_e1_e3/jobs_round3.json
