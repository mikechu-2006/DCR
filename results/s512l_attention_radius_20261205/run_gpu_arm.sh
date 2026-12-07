#!/bin/bash
# Launcher for one arm of the paired S512-L attention-radius experiment.
# ROLE is l128 or l512.  Both arms share ROOT and the same pretrain epoch plan.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/s512l_attention_radius_20261205
ROLE=${ROLE:?set ROLE=l128 or l512}
if [ "$ROLE" = "l128" ]; then UW=128; else UW=512; fi
mkdir -p "$ROOT/pretrain/$ROLE/s0" "$ROOT/emb/$ROLE" "$ROOT/checks" logs
export TORCHINDUCTOR_CACHE_DIR="/tmp/ti_${SLURM_JOB_ID:-local}_$ROLE"
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-local}_$ROLE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PEER=$([ "$ROLE" = "l128" ] && echo l512 || echo l128)
PEER_DIR="$ROOT/pretrain/$PEER/s0"
echo "[radius] role=$ROLE uw=$UW host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date +%F' '%T)"
# Only one running job may own this arm (guards against duplicate queue entries).
LOCK="$ROOT/.runlock_$ROLE"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "[radius] another $ROLE job already owns the lock; exiting without work"
  exit 0
fi
cleanup_lock() { rm -rf "$LOCK"; }
trap cleanup_lock EXIT

# ---- stage 0: acceptance checks (one job becomes the leader; fix-and-retry)
mkdir -p "$ROOT/checks"
if [ ! -f "$ROOT/checks/checks.json" ] && mkdir "$ROOT/checks/.leader" 2>/dev/null; then
  echo "[radius] role=$ROLE is check leader $(date +%T)"
  for attempt in $(seq 1 6); do
    if [ -f "$ROOT/checks/checks.json" ] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$ROOT/checks/checks.json'))['passed'] else 1)" 2>/dev/null; then
      echo "[radius] checks already passed"
      break
    fi
    rm -f "$ROOT/checks/checks.json"
    echo "[radius] stage0 checks attempt=$attempt $(date +%T)"
    set +e
    $PY scripts/radius_checks.py \
      --ckpt "$ROOT/old_s512l/checkpoints/best.pt" \
      --legacy-module "$ROOT/code_ref/full_chart_encoder_legacy.py" \
      --out "$ROOT/checks" --device cuda 2>&1 | tee "logs/checks_attempt$attempt.log"
    RC=${PIPESTATUS[0]}
    set -e
    if [ "$RC" = "0" ]; then echo "[radius] checks passed"; break; fi
    echo "[radius] checks failed rc=$RC; waiting for CODE_FIXED marker (up to 40 min)"
    if [ -f "$ROOT/ABORT" ]; then echo "[radius] ABORT"; exit 1; fi
    for i in $(seq 1 80); do
      if [ -f "$ROOT/CODE_FIXED" ]; then rm -f "$ROOT/CODE_FIXED"; break; fi
      if [ -f "$ROOT/ABORT" ]; then echo "[radius] ABORT"; exit 1; fi
      sleep 30
    done
  done
  touch "$ROOT/checks/.leader_done"
fi
PASS=0
for i in $(seq 1 240); do
  if [ -f "$ROOT/ABORT" ]; then echo "[radius] ABORT"; exit 1; fi
  if [ -f "$ROOT/checks/checks.json" ] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$ROOT/checks/checks.json'))['passed'] else 1)" 2>/dev/null; then
    PASS=1; break
  fi
  sleep 20
done
if [ "$PASS" != "1" ]; then echo "[radius] checks gate not passed"; exit 2; fi
echo "[radius] checks gate passed"

# ---- stage 1: paired pretraining (pace-sync early stop; comparison epoch = later stop)
if [ ! -f "$ROOT/pretrain/$ROLE/s0/DONE" ]; then
  echo "[radius] stage1 pretrain role=$ROLE $(date +%T) upper=$UW"
  $PY scripts/pretrain_full_chart_radius.py \
    --arm s512l --upper-window "$UW" \
    --out-dir "$ROOT/pretrain/$ROLE/s0" \
    --init-ckpt "$ROOT/init.pt" \
    --epochs 10 --schedule-epochs 10 \
    --early-stop-patience 2 --min-epochs 3 \
    --peer-status-dir "$PEER_DIR" \
    --batch-size 2 --grad-accum 2 --num-workers 8 \
    --max-hours 9 --device cuda --seed 0 2>&1 | tee logs/pretrain_$ROLE.log
else
  echo "[radius] pretrain already done for $ROLE"
fi

# ---- stage 2: shared epoch plan (wait for both summaries), then extract 1..E
$PY scripts/radius_epoch_plan.py --root "$ROOT" --wait-minutes 60 2>&1 | tee logs/epoch_plan_$ROLE.log
E=$($PY -c "import json;print(json.load(open('$ROOT/epoch_plan.json'))['E'])")
echo "[radius] extraction epochs=1..$E role=$ROLE $(date +%T)"
for e in $(seq 1 "$E"); do
  EE=$(printf "ep%02d" "$e")
  OUT="$ROOT/emb/$ROLE/$EE"
  if [ -f "$OUT/manifest.json" ]; then echo "[radius] skip $ROLE $EE"; continue; fi
  CKPT="$ROOT/pretrain/$ROLE/s0/checkpoints/epoch$(printf %02d $((e-1))).pt"
  echo "[radius] extract role=$ROLE $EE ckpt=$CKPT $(date +%T)"
  $PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$OUT" \
    --device cuda --batch-size 4 --num-workers 6 2>&1 | tee "logs/extract_${ROLE}_${EE}.log"
done

# ---- stage 3: old step-9307 L512 mask-swap diagnostic (l512 role only)
if [ "$ROLE" = "l512" ] && [ ! -f "$ROOT/emb/mask_swap_old_l512/manifest.json" ]; then
  echo "[radius] stage3 old-ckpt L512 swap extraction $(date +%T)"
  $PY scripts/extract_full_chart_embed.py \
    --ckpt "$ROOT/old_s512l/checkpoints/best.pt" \
    --upper-window 512 \
    --out-dir "$ROOT/emb/mask_swap_old_l512" \
    --device cuda --batch-size 4 --num-workers 6 2>&1 | tee logs/extract_mask_swap.log
fi

echo "[radius] DONE role=$ROLE $(date +%F' '%T)"
date +%F' '%T > "$ROOT/DONE_$ROLE"
