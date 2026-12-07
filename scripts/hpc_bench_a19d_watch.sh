#!/bin/bash
# Wait for the a19d GPU extraction + probe/calibration jobs, pull results,
# and write results/benchmark_attr/STATUS_BENCH_A19D.md. Run in background.
set -uo pipefail
HOST="aiaa3111_l01_066@hpc2login.hpc.hkust-gz.edu.cn"
ROOT="/home/mikechu/Documents/Projects/DCR"
OUT="$ROOT/results/benchmark_attr"
EXT="$1"
PRB="$2"
if [ -z "$EXT" ] || [ -z "$PRB" ]; then echo "usage: $0 <extract-job> <probe-job>"; exit 2; fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/a19d_watch.log") 2>&1
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=25"
RENV='export PATH=/opt/slurm/bin:$PATH; cd $HOME/DCR'
START=$(date +%s)
echo "=== watching a19d extract=$EXT probe=$PRB ($(date))"
EMPTY=0
while true; do
  NOW=$(date +%s)
  if [ $((NOW - START)) -gt 14400 ]; then echo "=== timeout 4h"; break; fi
  RAW=$($SSH "$HOST" "$RENV; echo BEGIN; squeue -h -j $EXT,$PRB -o '%i|%T|%r' 2>/dev/null; echo END" 2>/dev/null)
  if ! printf '%s' "$RAW" | grep -q 'END'; then echo "[wait] ssh hiccup $(date)"; sleep 90; continue; fi
  BODY=$(printf '%s\n' "$RAW" | sed -n '/BEGIN/,/END/p' | grep '|')
  ACTIVE=$(printf '%s\n' "$BODY" | awk -F'|' 'NF>=2 { if ($2=="RUNNING"||$2=="CONFIGURING"||$2=="COMPLETING") n++; else if ($2=="PENDING" && $3 !~ /DependencyNeverSatisfied/) n++ } END {print n+0}')
  if [ "$ACTIVE" -eq 0 ]; then EMPTY=$((EMPTY+1)); else EMPTY=0; fi
  echo "[wait] $(date) active=$ACTIVE streak=$EMPTY"
  [ "$EMPTY" -ge 2 ] && break
  sleep 120
done
echo "=== collecting ($(date))"
$SSH "$HOST" "$RENV; sacct -n -P -j $EXT,$PRB --format=JobID%12,JobName%20,State,ExitCode,Elapsed 2>/dev/null" > "$OUT/sacct_a19d.txt" || true
cat "$OUT/sacct_a19d.txt"
rsync -az "$HOST:~/DCR/results/benchmark_attr/" "$OUT/" 2>/dev/null || true
rsync -az --include 'slurm_bench_a19d_*' --include 'slurm_bench_attr_*' --exclude '*' "$HOST:~/DCR/" "$OUT/logs/" 2>/dev/null || true
{
  echo "# a19d added to VSRG benchmark ablation — $(date)"
  echo
  echo "extract job: $EXT  probe job: $PRB"
  echo
  echo "## sacct"; echo '~~~'; cat "$OUT/sacct_a19d.txt"; echo '~~~'
  echo
  echo "## eval summary"
  if [ -f "$OUT/eval/summary.csv" ]; then echo '~~~'; cat "$OUT/eval/summary.csv"; echo '~~~'; fi
} > "$OUT/STATUS_BENCH_A19D.md"
echo "=== DONE $(date)"
