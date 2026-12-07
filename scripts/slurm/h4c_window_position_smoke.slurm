#!/bin/bash
#SBATCH -p debug
#SBATCH -J dcr-wpc-smoke
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/d2v_e1_e3/wpc_smoke_%A.out
#SBATCH -e logs/d2v_e1_e3/wpc_smoke_%A.err
#
# 16 train charts x 2 cores x 3 views + original-entry QC.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
OUT=${OUT_DIR:-results/d2v_e1_e3/h4c/a20d/window_position_counterfactual/smoke}
HEADS=${HEADS_DIR:-results/d2v_e1_e3/h4c/a20d/threshold_probe/s1}
SPLITS=${SPLITS:-train}
EXTRA=""
if [ "${WITH_CONTROLS:-0}" = "1" ]; then EXTRA="--with-controls --control-charts ${CONTROL_CHARTS:-2}"; fi
mkdir -p "$OUT" logs/d2v_e1_e3
echo "[wpc-smoke] host=$(hostname) job=$SLURM_JOB_ID out=$OUT splits=$SPLITS controls=${WITH_CONTROLS:-0}"
$PY scripts/window_position_counterfactual.py --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt --config data2vec_main/configs/audio_style_a20_b.yaml --split-table data/processed/step1_h4c_s1.parquet --splits "$SPLITS" --n-charts "${N_CHARTS:-16}" --cores-per-chart "${CORES:-2}" --select first --heads-dir "$HEADS" --out-dir "$OUT" --device cuda --seed 0 --with-qc --qc-charts "${QC_CHARTS:-4}" --log-every 5 $EXTRA
$PY scripts/analyze_window_position_counterfactual.py --dir "$OUT" --heads-dir "$HEADS" --splits "$SPLITS"
echo "[wpc-smoke] DONE"
