#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
LOG=/data/disk2/home/wchu663/DCR/results/e3_e4/headvar/logs/l512_8h_nohup.log
for i in $(seq 1 240); do
  sleep 30
  if $SSH wchu663@121.12.5.46 "grep -q L512_8H_DONE $LOG" 2>/dev/null; then
    echo L512_8H_DONE
    $SSH wchu663@121.12.5.46 "grep -E '^\[start\]|^\[done\]|^\[fail\]' $LOG | tail -6"
    exit 0
  fi
  if ! $SSH wchu663@121.12.5.46 "pgrep -f run_l512_8h >/dev/null" 2>/dev/null; then
    echo L512_8H_GONE
    $SSH wchu663@121.12.5.46 "tail -30 $LOG"
    exit 1
  fi
done
echo WATCH_TIMEOUT
