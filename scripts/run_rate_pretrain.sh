#!/usr/bin/env bash
# L512 rate-augmented continued pretraining on the A6000 box (121.12.5.46:10084).
# Stages: plan | materialize | check | smoke | train
#   plan         rebuild the extended-epoch plan from the archived manifest
#   materialize  write data/osu_rate/<rate_pct>/<beatmap_id>.osu for every planned pair
#   check        CPU acceptance checks (1.0x identity, token counts, capacity)
#   smoke        short GPU runs (8 short charts, then 4 longest segments)
#   train        the real 3-epoch run into results/l512_rate_pretrain/rate_mix
set -euo pipefail
cd /data/disk2/home/wchu663/DCR
PY=${PY:-/data/disk2/home/wchu663/venvs/dcr/bin/python}
R=${R:-results/l512_rate_pretrain}
PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=/tmp/ti_rate_${USER}
export TRITON_CACHE_DIR=/tmp/triton_rate_${USER}
mkdir -p "$R/logs"
PLAN=data/processed/full_chart_rate_segments.parquet
BASE=data/processed/full_chart_segments.parquet
CFG=data2vec_main/configs/audio_style_a20.yaml
CKPT=${CKPT:-$R/start/epoch09.pt}
STAGE=${1:-help}

common() {
  local out=$1; shift
  "$PY" scripts/pretrain_full_chart_radius.py --arm s512l --upper-window 512 \
    --manifest "$PLAN" --val-manifest "$BASE" --config "$CFG" \
    --rate-osu-dir data/osu_rate --max-frames 24000 \
    --batch-size 2 --grad-accum 2 --num-workers "${WORKERS:-2}" \
    --cache-entries "${CACHE:-256}" --ckpt-every-steps "${CKPT_EVERY:-250}" \
    --min-avail-gib "${MIN_AVAIL:-1.2}" --pad-multiple "${PAD:-256}" \
    --lr 3e-5 --weight-decay 0.01 --warmup-frac 0.05 --dropout 0.1 \
    --mask-prob 0.065 --mask-length 10 --top-k 6 \
    --ema-start 0.9999 --ema-end 0.9999 --ema-anneal-steps 0 \
    --epochs 3 --init-ckpt "$CKPT" --no-early-stop \
    --max-hours "${MAX_HOURS:-24}" --save-every 1 --seed 0 --device cuda \
    --out-dir "$out" "$@"
}

case "$STAGE" in
  plan)
    "$PY" scripts/build_rate_manifest.py
    ;;
  materialize)
    "$PY" scripts/materialize_rate_osu.py --workers "${MWORKERS:-8}"
    ;;
  check)
    "$PY" scripts/check_rate_pipeline.py --charts 8
    "$PY" scripts/check_rate_pipeline.py --pick longest --charts 4
    ;;
  smoke)
    rm -rf "$R/smoke_short" "$R/smoke_long"
    common "$R/smoke_short" --limit-charts 8 --limit-steps 8 --num-workers 2
    common "$R/smoke_long" --limit-ids 4713750,4916205,4785276,3765936 \
      --limit-steps 4 --num-workers 2
    ;;
  speedtest)
    # short real-plan run used to compare throughput settings
    rm -rf "$R/speedtest"
    common "$R/speedtest" --limit-steps "${STEPS:-200}" --pad-multiple "${PAD:-256}" \
      --ckpt-every-steps 0 --min-avail-gib 0 2>&1 | tail -2
    "$PY" -c "import json;d=json.load(open('$R/speedtest/summary.json'));print('SPEEDTEST tokens',d['tokens_seen'],'pad',d['pad_tokens'],'secs',d['elapsed_s'],'tok_s',round(d['tokens_seen']/d['elapsed_s'],0))"
    rm -rf "$R/speedtest"
    ;;
  resume_test)
    # partial checkpoint -> --resume must continue at the same segment offset
    rm -rf "$R/resume_test"
    common "$R/resume_test" --limit-charts 8 --limit-steps 6 --ckpt-every-steps 2 \
      --min-avail-gib 0 2>&1 | grep -E "epoch_start|DONE|PAUSE" | tail -3
    common "$R/resume_test" --limit-charts 8 --limit-steps 6 --ckpt-every-steps 2 \
      --min-avail-gib 0 --resume "$R/resume_test/checkpoints/partial.pt" \
      2>&1 | grep -E "resumed|epoch_start|DONE|PAUSE" | tail -4
    rm -rf "$R/resume_test"
    ;;
  smoke_full)
    # same code path as the real run (3 mini epochs, validation, per-epoch checkpoints)
    rm -rf "$R/smoke_full"
    common "$R/smoke_full" --limit-charts 8 --num-workers 2 2>&1 | tee "$R/logs/smoke_full.log"
    rm -rf "$R/smoke_full/checkpoints"
    ;;
  train)
    if [ -f "$R/rate_mix/DONE" ]; then
      echo "[run-rate] $R/rate_mix/DONE already exists; nothing to do"
      exit 0
    fi
    RESUME=""
    if [ -f "$R/rate_mix/checkpoints/partial.pt" ]; then
      RESUME="--resume $R/rate_mix/checkpoints/partial.pt"
      echo "[run-rate] resuming from $R/rate_mix/checkpoints/partial.pt"
    fi
    sha256sum "$CKPT" "$PLAN" "$BASE" scripts/pretrain_full_chart_radius.py \
      scripts/build_rate_manifest.py scripts/materialize_rate_osu.py \
      scripts/check_rate_pipeline.py scripts/step2_chart_encoder.py \
      > "$R/provenance.sha256"
    LOG="$R/logs/train_rate_mix_$(date +%Y%m%d_%H%M%S).log"
    echo "[run-rate] host=$(hostname) start=$(date -Is) log=$LOG"
    common "$R/rate_mix" $RESUME 2>&1 | tee "$LOG"
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 2
    ;;
esac
