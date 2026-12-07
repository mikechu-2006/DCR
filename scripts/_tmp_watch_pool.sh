#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
LOG=/data/disk2/home/wchu663/DCR/results/e3_e4/logs/pool_mlp.log
for i in $(seq 1 480); do
  sleep 60
  if $SSH wchu663@121.12.5.46 "grep -q 'DONE' $LOG" 2>/dev/null; then
    echo "POOL_MLP_DONE after ~$i min"
    $SSH wchu663@121.12.5.46 "grep -E 'ENSEMBLE|best_ep=|B replay' $LOG | tail -12; echo ---; tail -4 $LOG"
    exit 0
  fi
  if ! $SSH wchu663@121.12.5.46 "pgrep -f fit_pool_mlp_swap >/dev/null" 2>/dev/null; then
    echo "POOL_MLP_PROCESS_GONE after ~$i min"
    $SSH wchu663@121.12.5.46 "tail -40 $LOG"
    exit 1
  fi
  if [ $((i % 10)) -eq 0 ]; then
    $SSH wchu663@121.12.5.46 "tail -2 $LOG" 2>/dev/null
  fi
done
echo WATCH_TIMEOUT
