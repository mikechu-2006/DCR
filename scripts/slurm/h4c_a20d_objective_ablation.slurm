#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-objabl-ssl
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/abl_ssl_%A_%a.out
#SBATCH -e logs/abl_ssl_%A_%a.err
#
# a20d pretraining-objective ablation, SSL stage (RECON vs D2V).
# Array: 0 = RECON, 1 = D2V.  Both arms share one init / window plan / mask
# stream and only differ in the prediction target.
#
#   STAGE=smoke  -> 50 steps (use -p debug, 30 min limit)
#   STAGE=pilot  -> full 20-epoch plan (11,040 steps on the 8,842-chart pool)
#
# Overridables: OUT, SEED, STAGE, EXTRA
set -euo pipefail
cd "$HOME/abl/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$PWD/data2vec_main"
PY="${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}"
OUT="${OUT:-$HOME/abl/runs/a20d_objective_ablation/h4c_s1}"
SEED="${SEED:-0}"
STAGE="${STAGE:-smoke}"
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) ARM=recon ;;
  1) ARM=data2vec ;;
  *) echo "bad array task ${SLURM_ARRAY_TASK_ID}"; exit 2 ;;
esac
PREP="$OUT/prep"
RUN="$OUT/pretrain/$ARM/seed$SEED"
mkdir -p "$RUN" logs
EXTRA_ARGS=(--objective "$ARM" --mask-before-conv
  --mask-seed "$SEED" --seed "$SEED"
  --ids-file "$PREP/clean_ids.txt" --plan "$PREP/plan/seed$SEED.jsonl"
  --init-backbone "$PREP/init/seed$SEED.pt"
  --config data2vec_main/configs/audio_style_a20.yaml
  --osu-dir data/osu_cache --export-backbone "$RUN/backbone.pt"
  --log-every 50 --save-every 0 --num-workers 6 --device cuda)
if [ "$ARM" = recon ]; then
  EXTRA_ARGS+=(--target-stats "$PREP/target_stats.json")
fi
if [ "$STAGE" = smoke ]; then
  EXTRA_ARGS+=(--max-steps 50)
fi
echo "[$(date +%H:%M:%S)] host=$(hostname) arm=$ARM seed=$SEED stage=$STAGE start"
"$PY" -m d2v_main.train "${EXTRA_ARGS[@]}" --out-dir "$RUN" ${EXTRA:-}
echo "[$(date +%H:%M:%S)] arm=$ARM stage=$STAGE DONE"
if [ -f "$RUN/backbone.pt" ]; then
  echo "[export] $RUN/backbone.pt $(du -h "$RUN/backbone.pt" | cut -f1)"
fi
