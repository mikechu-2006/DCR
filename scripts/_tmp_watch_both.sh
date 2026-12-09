#!/bin/bash
SSH="ssh -p 10084 -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlgorithms=+ssh-rsa -o PubkeyAcceptedAlgorithms=+ssh-rsa -o StrictHostKeyChecking=no"
P1=/data/disk2/home/wchu663/DCR/results/e3_e4/headvar/logs/phase1_nohup.log
OV=/data/disk2/home/wchu663/DCR/results/e3_e4/headvar/logs/order_variance_nohup.log
p1done=0; ovdone=0
for i in $(seq 1 720); do
  sleep 60
  if [ $p1done -eq 0 ]; then
    if $SSH wchu663@121.12.5.46 "grep -q HEADVAR_PHASE1_DONE $P1" 2>/dev/null; then p1done=1; echo "PHASE1_DONE ~$i min"; $SSH wchu663@121.12.5.46 "grep -E '^\[start\]|^\[done\]' $P1 | tail -10" 2>/dev/null; fi
  fi
  if [ $ovdone -eq 0 ]; then
    if $SSH wchu663@121.12.5.46 "grep -q ORDER_VARIANCE_DONE $OV" 2>/dev/null; then ovdone=1; echo "ORDERVAR_DONE ~$i min"; $SSH wchu663@121.12.5.46 "grep -E '^\[start\]|^\[done\]' $OV | tail -10" 2>/dev/null; fi
  fi
  if [ $p1done -eq 1 ] && [ $ovdone -eq 1 ]; then exit 0; fi
  if [ $((i % 15)) -eq 0 ]; then
    $SSH wchu663@121.12.5.46 "echo P1:; grep -E '^\[start\]|^\[done\]' $P1 | tail -2; echo OV:; grep -E '^\[start\]|^\[done\]' $OV | tail -2; echo TOK:; du -sh /data/disk2/home/wchu663/DCR/results/e3_e4/headvar/token_l128ep05 2>/dev/null" 2>/dev/null
  fi
done
echo WATCH_TIMEOUT
