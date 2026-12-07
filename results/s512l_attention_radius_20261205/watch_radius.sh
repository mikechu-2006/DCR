#!/bin/bash
# Background watcher: exits when the requested event happens (wakes the session).
#   MODE=checks   : acceptance checks written, or a GPU job disappeared
#   MODE=progress : first pretrain epoch finished on either arm, or job gone
#   MODE=done     : both GPU jobs finished (DONE markers or jobs gone)
#   MODE=start    : first GPU job running / checks / jobs gone
set -uo pipefail
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -l aiaa3111_l01_008"
H=hpc2login.hpc.hkust-gz.edu.cn
MODE=${MODE:-done}
SLEEP=${SLEEP:-60}
MAX=${MAX:-86400}
t0=$(date +%s)
while true; do
  out=$($SSH "$H" "bash ~/DCR/results/s512l_attention_radius_20261205/watch_state.sh" 2>/dev/null)
  if [ -n "$out" ]; then
    eval "$out"
    case "$MODE" in
      start)
        if [ "${GPU_RUNNING:-0}" = "1" ] || [ "${CHECKS:-0}" = "1" ] || [ "${GPU_PRESENT:-1}" = "0" ]; then echo "WATCH_EVENT start $out"; break; fi ;;
      checks)
        if [ "${CHECKS:-0}" = "1" ] || [ "${GPU_PRESENT:-1}" = "0" ]; then echo "WATCH_EVENT checks $out"; break; fi ;;
      progress)
        if [ "${E128:--1}" -ge 1 ] || [ "${E512:--1}" -ge 1 ] || [ "${GPU_PRESENT:-1}" = "0" ]; then echo "WATCH_EVENT progress $out"; break; fi ;;
      plan)
        if [ "${PLAN:-0}" = "1" ] || [ "${GPU_PRESENT:-1}" = "0" ]; then echo "WATCH_EVENT plan $out"; break; fi ;;
      l128run)
        if [ "${L128_RUN:-0}" = "1" ] || [ "${GPU_PRESENT:-1}" = "0" ]; then echo "WATCH_EVENT l128run $out"; break; fi ;;
      cpudone)
        if [ "${CPU_PRESENT:-1}" = "0" ] || [ "${CPU_JOB:-0}" = "1" ]; then echo "WATCH_EVENT cpudone $out"; break; fi ;;
      summary)
        if [ "${SUM_L128:-0}" = "1" ] || [ "${SUM_L512:-0}" = "1" ] || [ "${GPU_PRESENT:-1}" = "0" ]; then echo "WATCH_EVENT summary $out"; break; fi ;;
      first)
        if [ "${DONE_L128:-0}" = "1" ] || [ "${DONE_L512:-0}" = "1" ] || { [ "${GPU_RUNNING:-1}" = "0" ] && [ "${GPU_PRESENT:-1}" = "0" ]; }; then echo "WATCH_EVENT first $out"; break; fi ;;
      done)
        if [ "${GPU_PRESENT:-1}" = "0" ] || { [ "${DONE_L128:-0}" = "1" ] && [ "${DONE_L512:-0}" = "1" ]; }; then echo "WATCH_EVENT done $out"; break; fi ;;
      rescue)
        if [ "${DONE_L128:-0}" = "1" ] && [ "${DONE_L512:-0}" = "1" ]; then echo "WATCH_EVENT rescue $out"; break; fi
        if [ "${NOW_TS:-0}" -gt "${DEADLINE_TS:-9999999999}" ]; then echo "WATCH_EVENT rescue-timeout $out"; break; fi ;;
    esac
  fi
  if [ $(( $(date +%s) - t0 )) -gt "$MAX" ]; then echo "WATCH_TIMEOUT"; break; fi
  sleep "$SLEEP"
done
echo "WATCHER_EXIT $(date '+%F %T') mode=$MODE"
