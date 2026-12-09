#!/usr/bin/env bash
# L512 whole-chart B fine-tune driver (plan 2026-12-08).
#
#   bash scripts/run_l512_b_finetune.sh <stage>
#
# stages: check align profile train200 decide200 train500 decide500 train1000
#         finalize e2e200 all
#
# e2e200 = check -> train200 -> decide200 -> finalize
# all    = train200 -> decide200 -> (500 -> decide500 -> 1000 if gated) -> finalize
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/l512_b_finetune_20261208/s00
W=2
MB=65536
LR=1e-5
MILES200=0,50,100,200
MILES500=0,50,100,200,500
MILES1000=0,50,100,200,500,1000
STAGE=$1
if [ -z "$STAGE" ]; then STAGE=all; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p "$R"

cmd() {
  echo "[driver] $(date '+%F %T') $*" | tee -a "$R/driver.log"
  set -o pipefail
  "$@" 2>&1 | tee -a "$R/driver.log"
}

resume_target() {
  "$P" - "$1" <<'PY'
import json, sys
p = sys.argv[1]
try:
    d = json.load(open(p))["decision"]
except Exception:
    print(""); raise SystemExit(0)
r = d.get("resume_to")
print("" if r is None else int(r))
PY
}

train_at() {  # $1 steps, $2 milestone list, $3 fresh|resume
  if [ "$3" = "resume" ]; then
    cmd "$P" scripts/finetune_l512_bt.py train --steps "$1" --workers "$W" \
        --out "$R" --mb-tokens "$MB" --enc-lr "$LR" --milestones "$2" --resume || exit 1
  else
    cmd "$P" scripts/finetune_l512_bt.py train --steps "$1" --workers "$W" \
        --out "$R" --mb-tokens "$MB" --enc-lr "$LR" --milestones "$2" || exit 1
  fi
}

case "$STAGE" in
  check)     cmd "$P" scripts/finetune_l512_bt.py check   --workers 2 --out "$R" || exit 1 ;;
  align)     cmd "$P" scripts/finetune_l512_bt.py align   --workers 0 --out "$R" || exit 1 ;;
  profile)   cmd "$P" scripts/finetune_l512_bt.py profile --workers 2 --out "$R" --mb-tokens "$MB" || exit 1 ;;
  train200)  train_at 200 "$MILES200" fresh ;;
  decide200) cmd "$P" scripts/finetune_l512_bt.py decide  --at 200 --out "$R" || exit 1 ;;
  resume200) train_at 200 "$MILES200" resume ;;
  train500)  train_at 500 "$MILES500" resume ;;
  decide500) cmd "$P" scripts/finetune_l512_bt.py decide  --at 500 --out "$R" || exit 1 ;;
  train1000) train_at 1000 "$MILES1000" resume ;;
  finalize)  cmd "$P" scripts/finetune_l512_bt.py finalize --workers "$W" --out "$R" || exit 1 ;;
  e2e200)
    cmd "$P" scripts/finetune_l512_bt.py align   --workers 0 --out "$R" || exit 1
    train_at 200 "$MILES200" fresh
    cmd "$P" scripts/finetune_l512_bt.py decide  --at 200 --out "$R" || exit 1
    cmd "$P" scripts/finetune_l512_bt.py finalize --workers "$W" --out "$R" || exit 1
    ;;
  all)
    cmd "$P" scripts/finetune_l512_bt.py check --workers 2 --out "$R" || exit 1
    train_at 200 "$MILES200" fresh
    cmd "$P" scripts/finetune_l512_bt.py decide --at 200 --out "$R" || exit 1
    NEXT=$(resume_target "$R/decision_at_200.json")
    echo "[driver] decide200 -> resume_to='$NEXT'" | tee -a "$R/driver.log"
    if [ "$NEXT" = "500" ]; then
      train_at 500 "$MILES500" resume
      cmd "$P" scripts/finetune_l512_bt.py decide --at 500 --out "$R" || exit 1
      NEXT=$(resume_target "$R/decision_at_500.json")
      echo "[driver] decide500 -> resume_to='$NEXT'" | tee -a "$R/driver.log"
      if [ "$NEXT" = "1000" ]; then
        train_at 1000 "$MILES1000" resume
      fi
    fi
    cmd "$P" scripts/finetune_l512_bt.py finalize --workers "$W" --out "$R" || exit 1
    ;;
  *)
    echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
echo "[driver] $(date '+%F %T') stage '$STAGE' done" | tee -a "$R/driver.log"
