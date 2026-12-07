#!/bin/bash
# Watch the remote CPU diagnostics on lenovo-05 and pull results back when done.
set -uo pipefail
cd /home/mikechu/Documents/Projects/DCR
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no"
RH=wenhao@10.123.4.84
RW=/data2/wenhao/radius_work
for i in $(seq 1 300); do
  out=$($SSH $RH "cd $RW && ls diag/DONE diag/FAIL 2>/dev/null; tail -3 diag/run.log 2>/dev/null" 2>/dev/null)
  if echo "$out" | grep -q 'diag/DONE'; then echo "DIAG_DONE"; break; fi
  if echo "$out" | grep -q 'diag/FAIL'; then echo "DIAG_FAIL"; break; fi
  sleep 60
done
mkdir -p results/s512l_attention_radius_20261205/diag_remote
rsync -az -e "$SSH" "$RH:$RW/diag/" results/s512l_attention_radius_20261205/diag_remote/ 2>/dev/null || true
echo "WATCH_REMOTE_DIAG_END $(date '+%F %T')"
