#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
LOG=/data/disk2/home/wchu663/DCR/results/e3_e4/headvar/logs/sched_ckpt_nohup.log
for i in $(seq 1 240); do
  sleep 60
  if $SSH wchu663@121.12.5.46 "grep -q SCHED_CKPT_DONE $LOG" 2>/dev/null; then
    echo "SCHED_CKPT_DONE after ~$i min"
    $SSH wchu663@121.12.5.46 "grep -E '^\[start\]|^\[done\]|^\[fail\]' $LOG | tail -6; ls /data/disk2/home/wchu663/DCR/results/e3_e4/headvar/steps"
    exit 0
  fi
  if ! $SSH wchu663@121.12.5.46 "pgrep -f run_headvar_sched_ckpt >/dev/null" 2>/dev/null; then
    echo "SCHED_CKPT_GONE after ~$i min"; $SSH wchu663@121.12.5.46 "tail -30 $LOG"; exit 1
  fi
  if [ $((i % 10)) -eq 0 ]; then $SSH wchu663@121.12.5.46 "grep -E '^\[start\]|^\[done\]' $LOG | tail -2" 2>/dev/null; fi
done
echo WATCH_TIMEOUT
