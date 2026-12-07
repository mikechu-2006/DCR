#!/bin/bash
# Wait for the a20d objective-ablation HPC jobs, then pull their logs.
# Intended to run as a *local* background job so the agent can end its turn and
# be woken when the batch is complete.
# usage: scripts/hpc_a20d_ablation_watch.sh <label> "<jid1> [<jid2> ...]"
set -uo pipefail
HOST="${HPC_USER:-dsaa2012_065}@${HPC_HOST:-hpc2login.hpc.hkust-gz.edu.cn}"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=25 -o ServerAliveInterval=15"
LABEL="${1:?label}"
IDS="${2:?job ids}"
IDS_C=$(printf '%s' "$IDS" | tr ' ' ',')
OUT="${WATCH_OUT:-/home/mikechu/Documents/Projects/DCR/.tmp_abl}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/watch_$LABEL.log") 2>&1
echo "=== watch $LABEL jobs=$IDS start $(date)"
RENV='export PATH=/opt/slurm/bin:$PATH; cd $HOME/abl/DCR'
START=$(date +%s); EMPTY=0
while true; do
  NOW=$(date +%s)
  if [ $((NOW - START)) -gt 43200 ]; then echo "[wait] timeout 12h"; break; fi
  RAW=$($SSH "$HOST" "$RENV; echo BEGIN; squeue -h -j $IDS_C -o '%i|%T' 2>/dev/null; echo END" 2>/dev/null)
  if ! printf '%s\n' "$RAW" | grep -q 'END'; then
    echo "[wait] ssh hiccup $(date); sleep 120"; continue
  fi
  BODY=$(printf '%s\n' "$RAW" | sed -n '/BEGIN/,/END/p' | grep '|' || true)
  ACTIVE=$(printf '%s\n' "$BODY" | grep -c '|' || true)
  [ "$ACTIVE" -eq 0 ] && EMPTY=$((EMPTY+1)) || EMPTY=0
  echo "[wait] $(date) active=$ACTIVE streak=$EMPTY"
  [ "$EMPTY" -ge 2 ] && break
  sleep 120
done
echo "=== sacct $(date)"
$SSH "$HOST" "$RENV; sacct -n -P -j $IDS_C --format=JobID%14,JobName%18,State,ExitCode,Elapsed" > "$OUT/sacct_$LABEL.txt" 2>/dev/null || true
cat "$OUT/sacct_$LABEL.txt" 2>/dev/null || true
echo "=== logs"
$SSH "$HOST" "$RENV; ls -l logs/abl_* 2>/dev/null | tail -12" 2>/dev/null || true
$SSH "$HOST" "$RENV; for f in logs/abl_ssl_*.out; do echo \"--- \$f\"; tail -25 \"\$f\"; done" 2>/dev/null || true
echo "=== artifacts"
$SSH "$HOST" "$RENV; find runs/a20d_objective_ablation -maxdepth 5 -type f | head -40; du -sh runs/a20d_objective_ablation/* 2>/dev/null" 2>/dev/null || true
echo "=== done $(date)"
