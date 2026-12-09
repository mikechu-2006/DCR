#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
D=/data/disk2/home/wchu663/DCR/results/e3_e4/agg_ext
LOG=$D/levelB.log
for i in $(seq 1 240); do
  sleep 60
  if $SSH wchu663@121.12.5.46 "test -f $D/levelB/results.json && echo 1 || echo 0" 2>/dev/null | grep -q 1; then
    echo "LEVELB_DONE after ~$i min"
    $SSH wchu663@121.12.5.46 "grep -E 'ENSEMBLE|warm-start|best_ep=' $LOG | tail -24; echo ---; tail -2 $LOG"
    exit 0
  fi
  if ! $SSH wchu663@121.12.5.46 "pgrep -f fit_agg_ext >/dev/null" 2>/dev/null; then
    echo "LEVELB_PROCESS_GONE after ~$i min"
    $SSH wchu663@121.12.5.46 "tail -40 $LOG"
    exit 1
  fi
  if [ $((i % 10)) -eq 0 ]; then
    $SSH wchu663@121.12.5.46 "tail -2 $LOG" 2>/dev/null
  fi
done
echo WATCH_TIMEOUT
