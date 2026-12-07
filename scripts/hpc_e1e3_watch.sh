#!/bin/bash
# Wait for a set of HPC jobs (idempotent watcher), pull small result files and
# write a STATUS file.  Intended to run as a local background job so the agent
# can end its turn and be woken when the round is complete.
# usage: hpc_e1e3_watch.sh <label> "<jid1> [<jid2> ...]"
set -uo pipefail
ROOT="/home/mikechu/Documents/Projects/DCR"
HOST="${HPC_USER:-aiaa3111_l01_066}@hpc2login.hpc.hkust-gz.edu.cn"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=25 -o ServerAliveInterval=15"
RSH="$SSH"
LABEL="${1:?label}"
IDS="${2:?job ids}"
# squeue/sacct take a comma-separated list, not space-separated arguments
IDS_C=$(printf '%s' "$IDS" | tr ' ' ',')
OUT="$ROOT/results/d2v_e1_e3"
mkdir -p "$OUT" "$OUT/pretrain_meta" "$OUT/logs"
exec > >(tee -a "$OUT/watch_$LABEL.log") 2>&1
echo "=== watch $LABEL jobs: $IDS start $(date)"
RENV='export PATH=/opt/slurm/bin:$PATH; cd $HOME/DCR'
START=$(date +%s)
EMPTY=0
while true; do
  NOW=$(date +%s)
  if [ $((NOW - START)) -gt 43200 ]; then echo "[wait] timeout 12h"; break; fi
  RAW=$($SSH "$HOST" "$RENV; echo BEGIN; squeue -h -j $IDS_C -o '%i|%T' 2>/dev/null; echo END" 2>/dev/null)
  if ! printf '%s\n' "$RAW" | grep -q 'END'; then
    echo "[wait] ssh hiccup $(date); sleep 180"; continue
  fi
  BODY=$(printf '%s\n' "$RAW" | sed -n '/BEGIN/,/END/p' | grep '|' || true)
  ACTIVE=$(printf '%s\n' "$BODY" | grep -c '|' || true)
  if [ "$ACTIVE" -eq 0 ]; then EMPTY=$((EMPTY+1)); else EMPTY=0; fi
  echo "[wait] $(date) active=$ACTIVE streak=$EMPTY"
  [ "$EMPTY" -ge 2 ] && break
  sleep 180
done
echo "=== collect $(date)"
$SSH "$HOST" "$RENV; sacct -n -P -j $IDS_C --format=JobID%12,JobName%20,State,ExitCode,Elapsed" > "$OUT/sacct_$LABEL.txt" || true
cat "$OUT/sacct_$LABEL.txt" || true
# ---- pull small artifacts (never checkpoints)
rsync -az -e "$RSH" "$HOST:~/DCR/results/d2v_attr_d_cached/" "$ROOT/results/d2v_attr_d_cached/" 2>/dev/null || true
rsync -az -e "$RSH" "$HOST:~/DCR/results/d2v_e1_e3/" "$ROOT/results/d2v_e1_e3/" 2>/dev/null || true
rsync -az -e "$RSH" --include='*/' --include='config.yaml' --include='metrics.jsonl' \
  --include='train_log.jsonl' --exclude='checkpoints' --exclude='*.pt' \
  "$HOST:~/DCR/runs/d2v_e1_e3/" "$OUT/runs_meta/" 2>/dev/null || true
rsync -az -e "$RSH" --include='slurm_*' --exclude='*' "$HOST:~/DCR/" "$OUT/logs/" 2>/dev/null || true
# ---- status
{
  echo "# E1/E3 HPC watch: $LABEL"
  echo
  echo "- finished: $(date)"
  echo "- sacct: results/d2v_e1_e3/sacct_$LABEL.txt"
  echo
  echo '## pretrain checkpoints'
  $SSH "$HOST" "$RENV; ls -lh runs/d2v_e1_e3/h4c/pretrain/*/checkpoints/last.pt 2>/dev/null; \
    tail -3 runs/d2v_e1_e3/h4c/pretrain/*/metrics.jsonl 2>/dev/null" 2>/dev/null || true
  echo
  echo '## canary'
  $SSH "$HOST" "$RENV; ls runs/d2v_e1_e3/canary/ 2>/dev/null; cat runs/d2v_e1_e3/canary/metrics.json 2>/dev/null | head -40" 2>/dev/null || true
  echo
  echo '## Track B set-P4 5-seed summaries'
  find "$ROOT/results/d2v_attr_d_cached" -path '*setp4_5seed/summary.csv' -print 2>/dev/null | sort
  for f in $(find "$ROOT/results/d2v_attr_d_cached" -path '*setp4_5seed/summary.csv' 2>/dev/null); do
    echo "### $f"; tail -n +1 "$f" | head -8
  done
  echo
  echo '## a20shuf'
  find "$ROOT/results/d2v_attr_d_cached" -path '*a20shuf*' -maxdepth 4 -type f 2>/dev/null | head
  echo
  echo '## job states'
  cat "$OUT/sacct_$LABEL.txt" || true
} > "$OUT/STATUS_$LABEL.md"
echo "=== WATCH_DONE $LABEL $(date)"
