#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
D=/data/disk2/home/wchu663/DCR/results/e3_e4/agg_ext
LOG=$D/levelA.log
for i in $(seq 1 120); do
  sleep 45
  if $SSH wchu663@121.12.5.46 "test -f $D/levelA_scan.json && echo 1 || echo 0" 2>/dev/null | grep -q 1; then
    echo "LEVELA_DONE after ~$i"
    $SSH wchu663@121.12.5.46 "cat $D/summary.md; echo ---; tail -3 $LOG"
    exit 0
  fi
  if ! $SSH wchu663@121.12.5.46 "pgrep -f scan_agg_ext >/dev/null" 2>/dev/null; then
    echo "LEVELA_PROCESS_GONE after ~$i"
    $SSH wchu663@121.12.5.46 "tail -30 $LOG"
    exit 1
  fi
  if [ $((i % 4)) -eq 0 ]; then
    $SSH wchu663@121.12.5.46 "tail -2 $LOG" 2>/dev/null
  fi
done
echo WATCH_TIMEOUT
