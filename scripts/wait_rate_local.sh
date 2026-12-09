#!/usr/bin/env bash
# Wait for the A6000 rate_mix run, surviving sshd hiccups (the box drops
# connections under load).  Prints the verdict and tails, then exits.
set -uo pipefail
HOST=wchu663@121.12.5.46
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=60 -o ServerAliveCountMax=20"
for attempt in $(seq 1 200); do
  out=$(timeout 86400 $SSH "$HOST" 'cd /data/disk2/home/wchu663/DCR; while true; do if [ -f results/l512_rate_pretrain/rate_mix/DONE ]; then echo RUN_DONE; break; fi; if [ "$(grep -c PAUSE_FOR_MEMORY results/l512_rate_pretrain/logs/train_console.log 2>/dev/null)" != "0" ]; then echo PAUSED_FOR_MEMORY; break; fi; if grep -q Traceback results/l512_rate_pretrain/logs/train_console.log 2>/dev/null; then echo TRACEBACK; break; fi; if ! tmux has-session -t rate_mix 2>/dev/null; then echo SESSION_GONE; break; fi; sleep 120; done; echo ---LOG; tail -4 results/l512_rate_pretrain/logs/train_console.log; echo ---CKPT; ls -l --time-style=+%H:%M results/l512_rate_pretrain/rate_mix/checkpoints/ | tail -6; echo ---DISK; df -h ~ | tail -1; grep MemAvailable /proc/meminfo' 2>&1)
  rc=$?
  if printf "%s" "$out" | grep -qE "^(RUN_DONE|PAUSED_FOR_MEMORY|TRACEBACK|SESSION_GONE)"; then
    printf "%s\n" "$out"
    exit 0
  fi
  echo "[wait] ssh drop rc=$rc attempt=$attempt; retrying in 60s"
  sleep 60
done
echo "[wait] gave up"
exit 1
