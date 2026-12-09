#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J rate_mix
#SBATCH -N1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o logs/rate_mix_%j.out
#SBATCH -e logs/rate_mix_%j.err
#
# L512 rate-augmented continued pretraining (single arm).
# Plan: 12,300 charts at 1.0x plus 6,150 charts at each of 0.9/0.95/1.05/1.10 per
# extended epoch, 813,239,866 effective tokens over 3 epochs, starting from the
# ep10 checkpoint (step 31,025).  Idempotent and resumable: the rate corpus is
# materialised once and a killed job resumes from
# results/l512_rate_pretrain/rate_mix/checkpoints/partial.pt.
set -eo pipefail
cd "$HOME/DCR"
PY=${PY:-$HOME/venvs/dcr/bin/python}
export PATH=/usr/local/bin:/usr/bin:/bin:/opt/slurm/bin:$PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/ti_rate_${SLURM_JOB_ID:-x}"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton_rate_${SLURM_JOB_ID:-x}"
R=results/l512_rate_pretrain
PLAN=data/processed/full_chart_rate_segments.parquet
mkdir -p "$R/logs" "$R/rate_mix" logs
echo "[rate_mix] job=${SLURM_JOB_ID:-none} node=$(hostname) start=$(date -Is) py=$("$PY" -V 2>&1)"
echo "[rate_mix] gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"

if [ ! -f "$PLAN" ]; then
  echo "[rate_mix] building the extended-epoch plan"
  "$PY" scripts/build_rate_manifest.py
fi

if [ ! -f data/osu_rate/verify.json ] || \
   [ "$("$PY" -c "import json;print(json.load(open('data/osu_rate/verify.json'))['files'])" 2>/dev/null || echo 0)" != "49200" ]; then
  echo "[rate_mix] materialising the rate-shifted corpus"
  "$PY" scripts/materialize_rate_osu.py --workers "${MWORKERS:-8}"
fi

"$PY" scripts/check_rate_pipeline.py --charts 8
"$PY" scripts/check_rate_pipeline.py --pick longest --charts 4

if [ -f "$R/rate_mix/DONE" ]; then
  echo "[rate_mix] DONE already present; nothing to train"
  exit 0
fi
RESUME=""
if [ -f "$R/rate_mix/checkpoints/partial.pt" ]; then
  RESUME="--resume $R/rate_mix/checkpoints/partial.pt"
  echo "[rate_mix] resuming from partial.pt"
fi

"$PY" scripts/pretrain_full_chart_radius.py --arm s512l --upper-window 512 \
  --manifest "$PLAN" --val-manifest data/processed/full_chart_segments.parquet \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --rate-osu-dir data/osu_rate --max-frames 24000 \
  --batch-size 2 --grad-accum 2 --num-workers "${WORKERS:-8}" \
  --cache-entries "${CACHE:-1024}" --ckpt-every-steps "${CKPT_EVERY:-500}" \
  --min-avail-gib "${MIN_AVAIL:-4.0}" --pad-multiple "${PAD:-256}" \
  --lr 3e-5 --weight-decay 0.01 --warmup-frac 0.05 --dropout 0.1 \
  --mask-prob 0.065 --mask-length 10 --top-k 6 \
  --ema-start 0.9999 --ema-end 0.9999 --ema-anneal-steps 0 \
  --epochs 3 --init-ckpt "$R/start/epoch09.pt" --no-early-stop \
  --max-hours 11 --save-every 1 --seed 0 --device cuda \
  --out-dir "$R/rate_mix" $RESUME 2>&1 | tee "$R/logs/train_rate_mix_${SLURM_JOB_ID:-x}.log"
echo "[rate_mix] end=$(date -Is)"
