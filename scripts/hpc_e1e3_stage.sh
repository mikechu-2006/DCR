#!/bin/bash
# Stage code + H4c data + teacher signatures + Track-B split tables to the
# working HPC account (aiaa3111_l01_066).  Code/data only; no checkpoints.
set -euo pipefail
ROOT="/home/mikechu/Documents/Projects/DCR"
HOST="${HPC_USER:-aiaa3111_l01_066}@hpc2login.hpc.hkust-gz.edu.cn"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=25"
RSH="$SSH"
cd "$ROOT"
# Parents must exist before rsync (rsync cannot create multi-level dirs).
$SSH "$HOST" 'mkdir -p ~/DCR/results/d2v_e1_e3/teacher ~/DCR/logs/d2v_e1_e3 ~/DCR/data/processed'
echo "=== [1/6] code"
rsync -az -e "$RSH" \
  scripts/step2_chart_encoder.py scripts/step2_rank_eval.py scripts/rank_paired_delta.py \
  scripts/behavior_arm_eval.py scripts/step2_cm3p_rank.py scripts/run_p2_p4_multiseed.py \
  scripts/make_h4c_splits.py scripts/test_chart_encoder_channels.py \
  "$HOST:~/DCR/scripts/"
rsync -az -e "$RSH" scripts/slurm/h4c_pretrain.slurm scripts/slurm/h4c_behavior.slurm \
  scripts/slurm/h4c_canary.slurm scripts/slurm/h4c_linear.slurm \
  scripts/slurm/attr_p4_5seed.slurm scripts/slurm/a20shuf_train.slurm \
  scripts/slurm/a20shuf_extract.slurm scripts/slurm/a20shuf_probe.slurm \
  "$HOST:~/DCR/scripts/slurm/"
rsync -az -e "$RSH" data2vec_main/d2v_main/ "$HOST:~/DCR/data2vec_main/d2v_main/"
rsync -az -e "$RSH" data2vec_main/configs/ "$HOST:~/DCR/data2vec_main/configs/"
echo "=== [2/6] H4c splits + pretrain ids"
rsync -az -e "$RSH" data/processed/step1_h4c_s{1,2,3,4,5}.parquet \
  data/processed/step1_h4c_s{1,2,3,4,5}.json "$HOST:~/DCR/data/processed/"
rsync -az -e "$RSH" data2vec_main/splits/h4c/ "$HOST:~/DCR/data2vec_main/splits/h4c/"
echo "=== [3/6] teacher signatures"
rsync -az -e "$RSH" results/d2v_e1_e3/teacher/ "$HOST:~/DCR/results/d2v_e1_e3/teacher/" 2>/dev/null || true
echo "=== [4/6] set-P4 cached splits (5 seeds) + a0d content table"
rsync -az -e "$RSH" data/processed/chart_content_d2v_a0d-mclean.parquet "$HOST:~/DCR/data/processed/"
rsync -az -e "$RSH" data/processed/step1_mclean25_p4sets_cached_s{1,2,3,4,5}.parquet \
  data/processed/step1_mclean25_p4sets_cached_summary.json "$HOST:~/DCR/data/processed/"
echo "=== [5/6] logs dirs"
$SSH "$HOST" 'mkdir -p ~/DCR/logs/d2v_e1_e3 ~/DCR/runs/d2v_e1_e3/h4c/pretrain ~/DCR/results/d2v_e1_e3/teacher'
echo "=== [6/6] verify"
$SSH "$HOST" 'cd ~/DCR; ls data2vec_main/splits/h4c/; ls data/processed/step1_h4c_s*.parquet | head; ls results/d2v_e1_e3/teacher/ 2>/dev/null; ls data2vec_main/configs/audio_style_a19.yaml'
echo "=== STAGE_DONE"
