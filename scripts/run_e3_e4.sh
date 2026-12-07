#!/usr/bin/env bash
# E3 + E4 pipeline on the A6000 box (121.12.5.46:10084).
# Resumable: each step writes results/e3_e4/steps/<name>.done and is skipped on rerun.
set -uo pipefail
cd /data/disk2/home/wchu663/DCR || exit 1
PY=/data/disk2/home/wchu663/venvs/dcr/bin/python
R3=results/e3_e4
CKPT=results/s512l_attention_radius_20261205/pretrain/l512/s0/checkpoints/epoch07.pt
SPLIT=data/processed/step1_h4c_fixed180_a995_split.parquet
EMB=$R3/emb/l512/ep08
EMB_BATCH=${EMB_BATCH:-4}
EMB_WORKERS=${EMB_WORKERS:-3}
BLK_BATCH=${BLK_BATCH:-8}
BLK_WORKERS=${BLK_WORKERS:-3}
# triton needs CPython headers to build its driver helper; they were unpacked
# from the ubuntu python3.10-dev/libpython3.10-dev debs into ~/pylib.
PYINC=/data/disk2/home/wchu663/pylib/usr/include
export C_INCLUDE_PATH=$PYINC:$PYINC/python3.10
export CPATH=$C_INCLUDE_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MATRIX_THREADS=${MATRIX_THREADS:-12}
MATRIX_DEVICE=${MATRIX_DEVICE:-cuda}
PC_K=${PC_K:-8}
PC_EPOCHS=${PC_EPOCHS:-30}
mkdir -p "$R3/logs" "$R3/steps" "$EMB"
LOG="$R3/logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "=== E3/E4 pipeline start $(date +%F' '%T) host=$(hostname) python=$($PY -V 2>&1)"
echo "ckpt=$CKPT"

run_step() {
  local name="$1"; shift
  if [ -f "$R3/steps/$name.done" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name $(date +%F' '%T)"
  "$@"
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[fail] $name rc=$rc $(date +%F' '%T)"; exit $rc; fi
  date +%F' '%T > "$R3/steps/$name.done"
  echo "[done] $name $(date +%F' '%T)"
}

step_extract_emb() {
  "$PY" scripts/extract_full_chart_e4.py --ckpt "$CKPT" \
    --out-dir "$EMB" --globals-dir "$R3/globals/l512/ep08" \
    --batch-size "$EMB_BATCH" --num-workers "$EMB_WORKERS" --device cuda
}

step_extract_blocks() {
  "$PY" scripts/extract_full_chart_blocks.py --ckpt "$CKPT" \
    --out-dir "$R3/blocks" --batch-size "$BLK_BATCH" \
    --num-workers "$BLK_WORKERS" --device cuda
}

step_matrix() {
  # arm A uses numpy L-BFGS; keep BLAS thread count in line with --threads
  OMP_NUM_THREADS="$MATRIX_THREADS" MKL_NUM_THREADS="$MATRIX_THREADS" \
    OPENBLAS_NUM_THREADS="$MATRIX_THREADS" \
    "$PY" scripts/fit_radius_readout_matrix.py --emb-root "$R3/emb" \
    --radii l512 --epochs ep08 --arms A,B,BD3z --out-dir "$R3/matrix" \
    --split-table "$SPLIT" --threads "$MATRIX_THREADS" --device "$MATRIX_DEVICE" \
    --seeds 0,1,2 --epochs-readout 40 --patience 6 --batch-pairs 8192 \
    --lr 1e-3 --wd 1e-4 --hidden 128 --max-pairs 2000000
}

step_b_scores() {
  "$PY" scripts/e3_dump_b_scores.py --matrix-root "$R3/matrix" --unit l512/ep08 \
    --emb-dir "$EMB" --out-dir "$R3/b_scores"
}

step_e4() {
  "$PY" scripts/fit_global_aggregation.py --matrix-root "$R3/matrix" --unit l512/ep08 \
    --emb-dir "$EMB" --globals-dir "$R3/globals/l512/ep08" --split-table "$SPLIT" \
    --out-dir "$R3/e4" --arms mean,meang,softmax,transformer --seeds 0,1,2 \
    --epochs 40 --patience 6 --batch-pairs 8192 --lr 1e-3 --wd 1e-4 --hidden 128 \
    --device cuda --threads 8
}

step_e3_real() {
  "$PY" scripts/fit_order_heads.py --mode real --emb-dir "$EMB" \
    --blocks-dir "$R3/blocks" --bscores-dir "$R3/b_scores" --split-table "$SPLIT" \
    --out-dir "$R3/e3" --arms inv,order --seed 0,1,2 --epochs 40 --patience 6 \
    --batch-pairs 8192 --lr 1e-3 --wd 1e-4 --d-model 256 --d-ff 512 --layers 2 \
    --heads 4 --hidden 128 --dropout 0.1 --device cuda --threads 8
}

step_e3_pc() {
  "$PY" scripts/fit_order_heads.py --mode positive_control \
    --blocks-dir "$R3/blocks" --out-dir "$R3/e3/positive_control" \
    --arms inv,order --seed 0 --pc-k "$PC_K" --epochs "$PC_EPOCHS" \
    --batch-pairs 2048 --lr 1e-3 --wd 1e-4 --device cuda --threads 8
}

step_e3_diag() {
  "$PY" scripts/fit_order_heads.py --mode diagnostics --emb-dir "$EMB" \
    --blocks-dir "$R3/blocks" --bscores-dir "$R3/b_scores" --split-table "$SPLIT" \
    --out-dir "$R3/e3/diagnostics" --heads-root "$R3/e3" --seed 0,1,2 \
    --diag-reps 3 --device cuda --threads 8
}

step_analysis() {
  "$PY" scripts/analyze_e3_e4.py --matrix-root "$R3/matrix" --unit l512/ep08 \
    --e4-out "$R3/e4" --e3-out "$R3/e3" --split-table "$SPLIT" \
    --out "$R3/analysis.json" --summary "$R3/summary.md" --reps 2000
}

run_step extract_emb step_extract_emb
run_step extract_blocks step_extract_blocks
run_step matrix step_matrix
run_step b_scores step_b_scores
run_step e4 step_e4
run_step e3_real step_e3_real
run_step e3_positive_control step_e3_pc
run_step e3_diagnostics step_e3_diag
run_step analysis_v1 step_analysis
echo "=== PIPELINE_DONE $(date +%F' '%T)"