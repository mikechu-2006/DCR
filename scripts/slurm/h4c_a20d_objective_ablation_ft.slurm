#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-objabl-ft
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/abl_ft_%A_%a.out
#SBATCH -e logs/abl_ft_%A_%a.err
#
# a20d pretraining-objective ablation, downstream stage.
# Array: 0 = RECON, 1 = D2V (new paired recipe), 2 = D2V_LEGACY (existing a20d
# checkpoint, post-conv masking / 12,767-chart pool) for attribution.
#
# All three arms: same split, same ChartHead init (--head-seed 0), same pair
# views, full FT.  Training does not touch test (--skip-final-export); val is
# scored in-job from last.pt and the 300k snapshot.
#
# Overridables: OUT, SEED, PAIR_VIEWS, EXTRA
set -euo pipefail
cd "$HOME/abl/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$PWD/data2vec_main"
PY="${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}"
OUT="${OUT:-$HOME/abl/runs/a20d_objective_ablation/h4c_s1}"
SEED="${SEED:-0}"
PAIR_VIEWS="${PAIR_VIEWS:-1000000}"
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) ARM=recon ;;
  1) ARM=d2v ;;
  2) ARM=d2v_legacy ;;
  *) echo "bad array task"; exit 2 ;;
esac
RUN="$OUT/ft/$ARM/seed$SEED"
mkdir -p "$RUN" logs
INIT_ARGS=()
case "$ARM" in
  recon) INIT_ARGS=(--init-backbone "$OUT/pretrain/recon/seed$SEED/backbone.pt") ;;
  d2v)   INIT_ARGS=(--init-backbone "$OUT/pretrain/data2vec/seed$SEED/backbone.pt") ;;
  d2v_legacy) INIT_ARGS=(--init d2v --ckpt "$HOME/DCR/runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt") ;;
esac
COMMON=(--task rank --loss bt --pool mean --freeze none --rank-weighting pair
  --config data2vec_main/configs/audio_style_a20.yaml
  --split-table data/processed/step1_h4c_s1.parquet --osu-dir data/osu_cache
  --window-sec 16 --frame-hz 100 --windows-per-chart 4 --max-windows 24
  --players-per-batch 4 --charts-per-player 6 --pair-views "$PAIR_VIEWS"
  --snapshot-pair-views 300000 --patience 0 --eval-every 0 --save-every 0
  --export-checkpoint last --log-every 50 --lr-encoder 5e-5 --lr-head 5e-4
  --bf16 --device cuda --seed 0 --head-seed 0 --skip-final-export
  --out-dir "$RUN")
echo "[$(date +%H:%M:%S)] host=$(hostname) arm=$ARM seed=$SEED start"
"$PY" scripts/step2_chart_encoder.py "${COMMON[@]}" "${INIT_ARGS[@]}" ${EXTRA:-}
echo "[$(date +%H:%M:%S)] arm=$ARM train DONE; scoring val"
for BUDGET in 300k 1m; do
  CKPT="$RUN/last.pt"
  if [ "$BUDGET" = 300k ]; then CKPT="$RUN/views_300000.pt"; fi
  if [ ! -f "$CKPT" ]; then echo "[score] missing $CKPT"; continue; fi
  S="$OUT/ft_score/$ARM/seed$SEED/$BUDGET"
  mkdir -p "$S"
  "$PY" scripts/step2_chart_encoder.py --task rank --score-only \
    --config data2vec_main/configs/audio_style_a20.yaml \
    --checkpoint "$CKPT" --checkpoint-kind last \
    --split-table data/processed/step1_h4c_s1.parquet \
    --rank-weighting pair --osu-dir data/osu_cache --max-windows 24 \
    --score-splits val --repeat-eval 2 --eval-diff-tol 1e-6 --device cuda --seed 0 \
    --out-dir "$S" || echo "[score] FAILED $BUDGET"
done
echo "[$(date +%H:%M:%S)] arm=$ARM FT_DONE"
