#!/bin/bash
# One (role, seed) arm of the paired S512-L radius replication.
# Fixed 5 epochs (10-epoch LR schedule truncated), then extract ep03 + ep05.
# Re-runnable: finished stages are skipped.  Env: ROLE=l128|l512, SEED=1|2.
set -eo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
# Prefer the stream-copied seed-0 environment (torch 2.11.0+cu128); fall back
# to the account env (then the version switch below falls back to eager kernels).
PY="$HOME/.conda/envs/DCR211/bin/python"
if [ ! -x "$PY" ]; then PY="$HOME/.conda/envs/DCR/bin/python"; fi
ROOT=results/s512l_attention_radius_20261205
if [ "$ROLE" != "l128" ] && [ "$ROLE" != "l512" ]; then echo "[seed] bad ROLE=$ROLE"; exit 1; fi
if [ "$SEED" != "1" ] && [ "$SEED" != "2" ]; then echo "[seed] bad SEED=$SEED"; exit 1; fi
if [ "$ROLE" = "l128" ]; then UW=128; else UW=512; fi
OUT="$ROOT/pretrain/$ROLE/s$SEED"
EMB="$ROOT/emb/$ROLE/s$SEED"
INIT="$ROOT/init/seed$SEED.pt"
LOG="$ROOT/logs"
mkdir -p "$OUT" "$EMB" "$LOG"
JOBID="$SLURM_JOB_ID"; [ -z "$JOBID" ] && JOBID=local
# torch 2.5.1 (dsaa2012_065 env) cannot trace create_block_mask or the flex
# kernel under dynamo; the seed-0 env used torch 2.11 where the compiled path
# works.  Fall back to eager kernels only on 2.5.x; numerics are identical.
TORCHV=$($PY -c "import torch;print(torch.__version__)" 2>/dev/null | cut -d+ -f1)
case "$TORCHV" in
  2.5.*) echo "[seed] torch $TORCHV -> eager block mask + eager flex kernel";
         export DCR_COMPILE_BLOCK_MASK=0 DCR_FLEX_COMPILE=0 ;;
  *)     echo "[seed] torch $TORCHV -> default compiled block mask + flex kernel" ;;
esac
export TORCHINDUCTOR_CACHE_DIR="/tmp/ti-$JOBID-$ROLE-s$SEED"
export TRITON_CACHE_DIR="/tmp/triton-$JOBID-$ROLE-s$SEED"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOCK="$ROOT/.runlock_$ROLE-s$SEED"
if ! mkdir "$LOCK" 2>/dev/null; then echo "[seed] lock held $LOCK; exiting without work"; exit 0; fi
trap 'rm -rf "$LOCK"' EXIT
echo "[seed] host=$(hostname) job=$JOBID role=$ROLE seed=$SEED upper=$UW start=$(date +%Y-%m-%d_%H:%M:%S)"
$PY -c "import torch;print('[seed] torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
if [ ! -f "$OUT/DONE_PRETRAIN" ]; then
  TLOG="$LOG/pretrain_$ROLE-s$SEED.log"
  $PY scripts/pretrain_full_chart_radius.py \
    --arm s512l --upper-window "$UW" \
    --out-dir "$OUT" --init-ckpt "$INIT" \
    --epochs 5 --schedule-epochs 10 \
    --early-stop-patience 99 --min-epochs 5 \
    --batch-size 2 --grad-accum 2 --num-workers 8 \
    --max-hours 4.5 --device cuda --seed "$SEED" 2>&1 | tee "$TLOG"
  touch "$OUT/DONE_PRETRAIN"
else
  echo "[seed] pretrain already done"
fi
for e in 03 05; do
  if [ -f "$EMB/ep$e/manifest.json" ]; then echo "[seed] skip extraction ep$e"; continue; fi
  N=$((10#$e - 1))
  CKPT="$OUT/checkpoints/epoch$(printf %02d "$N").pt"
  ELOG="$LOG/extract_$ROLE-s$SEED-ep$e.log"
  echo "[seed] extract role=$ROLE seed=$SEED ep$e ckpt=$CKPT $(date +%T)"
  $PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$EMB/ep$e" \
    --device cuda --batch-size 4 --num-workers 6 2>&1 | tee "$ELOG"
done
touch "$ROOT/DONE_$ROLE-s$SEED"
echo "[seed] DONE host=$(hostname) role=$ROLE seed=$SEED $(date +%Y-%m-%d_%H:%M:%S)"
