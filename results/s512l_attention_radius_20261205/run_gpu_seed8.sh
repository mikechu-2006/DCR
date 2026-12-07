#!/bin/bash
# E1a epoch-interaction fallback: same init/data order as the 5-epoch arm but
# trained for 8 epochs (10-epoch LR schedule truncated), then extract ep08.
# Env: ROLE=l128|l512, SEED=1|2.
set -eo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY="$HOME/.conda/envs/DCR211/bin/python"
if [ ! -x "$PY" ]; then PY="$HOME/.conda/envs/DCR/bin/python"; fi
ROOT=results/s512l_attention_radius_20261205
if [ "$ROLE" != "l128" ] && [ "$ROLE" != "l512" ]; then echo "[seed8] bad ROLE=$ROLE"; exit 1; fi
if [ "$SEED" != "1" ] && [ "$SEED" != "2" ]; then echo "[seed8] bad SEED=$SEED"; exit 1; fi
if [ "$ROLE" = "l128" ]; then UW=128; else UW=512; fi
OUT="$ROOT/pretrain8/$ROLE/s$SEED"
EMB="$ROOT/emb/$ROLE/s$SEED"
INIT="$ROOT/init/seed$SEED.pt"
LOG="$ROOT/logs"
mkdir -p "$OUT" "$EMB" "$LOG"
JOBID="$SLURM_JOB_ID"; [ -z "$JOBID" ] && JOBID=local
export TORCHINDUCTOR_CACHE_DIR="/tmp/ti8-$JOBID-$ROLE-s$SEED"
export TRITON_CACHE_DIR="/tmp/triton8-$JOBID-$ROLE-s$SEED"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TORCHV=$($PY -c "import torch;print(torch.__version__)" 2>/dev/null | cut -d+ -f1)
case "$TORCHV" in
  2.5.*) export DCR_COMPILE_BLOCK_MASK=0 DCR_FLEX_COMPILE=0 ;;
esac
LOCK="$ROOT/.runlock8_$ROLE-s$SEED"
if ! mkdir "$LOCK" 2>/dev/null; then echo "[seed8] lock held; exit"; exit 0; fi
trap 'rm -rf "$LOCK"' EXIT
echo "[seed8] host=$(hostname) job=$JOBID role=$ROLE seed=$SEED upper=$UW start=$(date +%Y-%m-%d_%H:%M:%S)"
$PY -c "import torch;print('[seed8] torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
if [ ! -f "$OUT/DONE_PRETRAIN" ]; then
  TLOG="$LOG/pretrain8_$ROLE-s$SEED.log"
  $PY scripts/pretrain_full_chart_radius.py \
    --arm s512l --upper-window "$UW" \
    --out-dir "$OUT" --init-ckpt "$INIT" \
    --epochs 8 --schedule-epochs 10 \
    --early-stop-patience 99 --min-epochs 8 \
    --batch-size 2 --grad-accum 2 --num-workers 8 \
    --max-hours 6.0 --device cuda --seed "$SEED" 2>&1 | tee "$TLOG"
  touch "$OUT/DONE_PRETRAIN"
else
  echo "[seed8] pretrain already done"
fi
if [ ! -f "$EMB/ep08/manifest.json" ]; then
  CKPT="$OUT/checkpoints/epoch07.pt"
  ELOG="$LOG/extract8_$ROLE-s$SEED-ep08.log"
  $PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$EMB/ep08" \
    --device cuda --batch-size 4 --num-workers 6 2>&1 | tee "$ELOG"
else
  echo "[seed8] extraction already done"
fi
touch "$ROOT/DONE8_$ROLE-s$SEED"
echo "[seed8] DONE host=$(hostname) role=$ROLE seed=$SEED $(date +%Y-%m-%d_%H:%M:%S)"
