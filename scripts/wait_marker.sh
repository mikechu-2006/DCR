#!/usr/bin/env bash
# Wait for an A6000 marker file, surviving sshd hiccups.
set -uo pipefail
HOST=wchu663@121.12.5.46
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=60 -o ServerAliveCountMax=20"
MARKER=${1:?marker path}
SESSION=${2:-}
for attempt in $(seq 1 200); do
  out=$(timeout 86400 $SSH "$HOST" "cd /data/disk2/home/wchu663/DCR; while true; do if [ -f $MARKER ]; then echo MARKER_PRESENT; break; fi; if [ -n "$SESSION" ] && ! tmux has-session -t $SESSION 2>/dev/null; then echo SESSION_GONE; break; fi; sleep 60; done; echo ---TAIL; tail -12 logs/emb_extract.log 2>/dev/null; echo ---DISK; df -h ~ | tail -1" 2>&1)
  rc=$?
  if printf "%s" "$out" | grep -qE "^(MARKER_PRESENT|SESSION_GONE)"; then printf "%s\n" "$out"; exit 0; fi
  echo "[wait] ssh drop rc=$rc attempt=$attempt; retry in 60s"
  sleep 60
done
echo "[wait] gave up"; exit 1
