#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
RLOG=/data/disk2/home/wchu663/DCR/results/e3_e4/logs/nohup4.log
for i in $(seq 1 720); do
  sleep 60
  OUT=$($SSH wchu663@121.12.5.46 "grep -c PIPELINE_DONE $RLOG 2>/dev/null || echo 0" 2>/dev/null)
  if [ "$OUT" = "1" ]; then
    echo "PIPELINE_DONE after ~$i min"
    $SSH wchu663@121.12.5.46 "tail -8 $RLOG; echo ---; ls /data/disk2/home/wchu663/DCR/results/e3_e4/steps; echo ---; cat /data/disk2/home/wchu663/DCR/results/e3_e4/summary.md 2>/dev/null | head -80"
    exit 0
  fi
  ALIVE=$($SSH wchu663@121.12.5.46 "pgrep -f 'bash scripts/run_e3_e4.sh' >/dev/null && echo 1 || echo 0" 2>/dev/null)
  if [ "$ALIVE" = "0" ]; then
    echo "PROCESS_GONE after ~$i min"
    $SSH wchu663@121.12.5.46 "tail -60 $RLOG; echo ---; ls /data/disk2/home/wchu663/DCR/results/e3_e4/steps"
    exit 1
  fi
  if [ $((i % 10)) -eq 0 ]; then
    $SSH wchu663@121.12.5.46 "grep -E '^\[done\]|ENSEMBLE|best_ep=' $RLOG | tail -2; tail -1 $RLOG" 2>/dev/null
  fi
done
echo WATCH_TIMEOUT
