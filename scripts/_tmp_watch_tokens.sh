#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
TS=/data/disk2/home/wchu663/DCR/results/e3_e4/token_states
LOG=/data/disk2/home/wchu663/DCR/results/e3_e4/logs/token_extract.log
for i in $(seq 1 240); do
  sleep 45
  DONE=$($SSH wchu663@121.12.5.46 "test -f $TS/index.parquet && echo 1 || echo 0" 2>/dev/null)
  if [ "$DONE" = "1" ]; then
    echo "TOKEN_EXTRACT_DONE after ~$i"
    $SSH wchu663@121.12.5.46 "tail -4 $LOG; du -sh $TS; ls -la $TS"
    exit 0
  fi
  ALIVE=$($SSH wchu663@121.12.5.46 "pgrep -f extract_full_chart_token_states >/dev/null && echo 1 || echo 0" 2>/dev/null)
  if [ "$ALIVE" = "0" ]; then
    echo "EXTRACT_PROCESS_GONE after ~$i"
    $SSH wchu663@121.12.5.46 "tail -30 $LOG"
    exit 1
  fi
done
echo WATCH_TIMEOUT
