#!/bin/bash
#SBATCH -p i64m1tga800ue
#SBATCH -J dcr-wpc
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/d2v_e1_e3/wpc_%A.out
#SBATCH -e logs/d2v_e1_e3/wpc_%A.err
#
# val/test 256 charts x 6 cores x 3 views (+ 64-chart PE controls), then stats.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/window_position_counterfactual/s1}
HEADS=${HEADS_DIR:-results/d2v_e1_e3/h4c/a20d/threshold_probe/s1}
SPLITS=${SPLITS:-val,test}
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[wpc] host=$(hostname) job=$SLURM_JOB_ID out=$OUT splits=$SPLITS"
$PY scripts/window_position_counterfactual.py --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt --config data2vec_main/configs/audio_style_a20_b.yaml --split-table data/processed/step1_h4c_s1.parquet --splits "$SPLITS" --n-charts "${N_CHARTS:-256}" --cores-per-chart "${CORES:-6}" --select random --with-controls --control-charts "${CONTROL_CHARTS:-64}" --heads-dir "$HEADS" --out-dir "$OUT" --device cuda --seed 0 --with-qc --qc-charts "${QC_CHARTS:-4}" --log-every 25
$PY scripts/analyze_window_position_counterfactual.py --dir "$OUT" --heads-dir "$HEADS" --splits "$SPLITS"
echo "[wpc] DONE"
