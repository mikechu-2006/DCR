#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-h4c-beh
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/d2v_e1_e3/beh_%A_%a.out
#SBATCH -e logs/d2v_e1_e3/beh_%A_%a.err
#
# One behaviour arm of the E1/E3 implementation plan, s1 run order:
#   env ARM=A|B|C|D  SEED=1 ATTR=a19d|a20d
# A uses the 8ch H4c checkpoint, B/C/D use the selected ATTR checkpoint.
# Fixed 1M pair views, 300k atomic snapshot, no early stop, no optimizer in
# checkpoints.  Scoring for both budgets runs in the same job (GPU is idle then).
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ARM="${ARM:?set ARM=A|B|C|D}"
SEED="${SEED:-1}"
ATTR="${ATTR:?set ATTR=a19d|a20d}"
# RUN_NAME lets the placebo reuse the D code path with a distinct output name.
RUN="${RUN_NAME:-$ARM}"
RANK_WEIGHTING="${RANK_WEIGHTING:-pair}"
SIG="${TEACHER_SIG:-results/d2v_e1_e3/teacher/s$SEED/signature.parquet}"
# A is ATTR-independent; TREE_ATTR=shared keeps it out of the undecided ATTR
# tree until the backbone choice is made (a symlink is added for eval later).
TREE="${TREE_ATTR:-$ATTR}"
case "$ARM" in A) ;; B|C|D) ;; *) echo "bad ARM=$ARM"; exit 2 ;; esac
case "$ATTR" in a19d) CFG=audio_style_a19.yaml ;; a20d) CFG=audio_style_a20.yaml ;; *) echo "bad ATTR=$ATTR"; exit 2 ;; esac
if [ "$ARM" = A ]; then
  SSL=runs/d2v_e1_e3/h4c/pretrain/base8
  CFG=audio_style_base.yaml
else
  SSL=runs/d2v_e1_e3/h4c/pretrain/$ATTR
fi
TRAIN=runs/d2v_e1_e3/h4c/$TREE/train/$RUN/s$SEED
mkdir -p "$TRAIN" logs/d2v_e1_e3
echo "[$(date +%H:%M:%S)] host=$(hostname) arm=$ARM attr=$ATTR seed=$SEED start"
COMMON=(--init d2v --config "data2vec_main/configs/$CFG" --ckpt "$SSL/checkpoints/last.pt" \
  --split-table "data/processed/step1_h4c_s$SEED.parquet" --osu-dir data/osu_cache \
  --window-sec 16 --frame-hz 100 --windows-per-chart 4 --max-windows 24 \
  --players-per-batch 4 --charts-per-player 6 --pair-views 1000000 \
  --rank-weighting "$RANK_WEIGHTING" \
  --snapshot-pair-views 300000 --patience 0 --eval-every 0 --save-every 0 \
  --export-checkpoint last --log-every 50 --lr-encoder 5e-5 --lr-head 5e-4 \
  --bf16 --device cuda --seed 0 --no-save-optimizer --out-dir "$TRAIN")
case "$ARM" in
  A) $PY scripts/step2_chart_encoder.py --task rank --freeze topk --unfreeze-blocks 4 "${COMMON[@]}" ;;
  B) $PY scripts/step2_chart_encoder.py --task rank --freeze all "${COMMON[@]}" ;;
  C) $PY scripts/step2_chart_encoder.py --task rank --freeze topk --unfreeze-blocks 4 --align-aux-head "${COMMON[@]}" ;;
  D) $PY scripts/step2_chart_encoder.py --task teacher --aux mean --teacher-dim 1 --teacher-weight 1.0 \
       --teacher-signature "$SIG" \
       --freeze topk --unfreeze-blocks 4 --align-aux-head "${COMMON[@]}" ;;
esac
echo "[$(date +%H:%M:%S)] arm=$ARM run=$RUN train DONE"
# ---- score both budgets in the same job (no extra GPU queue)
for BUDGET in 300k 1m; do
  CKPT="$TRAIN/last.pt"
  if [ "$BUDGET" = 300k ]; then CKPT="$TRAIN/views_300000.pt"; fi
  OUT="runs/d2v_e1_e3/h4c/$TREE/$BUDGET/$RUN/s$SEED"
  mkdir -p "$OUT"
  echo "[$(date +%H:%M:%S)] score arm=$ARM run=$RUN budget=$BUDGET ckpt=$CKPT"
  $PY scripts/step2_chart_encoder.py --task rank --score-only --config "data2vec_main/configs/$CFG" \
    --checkpoint "$CKPT" --split-table "data/processed/step1_h4c_s$SEED.parquet" \
    --rank-weighting "$RANK_WEIGHTING" \
    --osu-dir data/osu_cache --max-windows 24 --repeat-eval 2 --device cuda --seed 0 \
    --out-dir "$OUT"
done
echo "[$(date +%H:%M:%S)] arm=$ARM BEHAVIOR_DONE"
