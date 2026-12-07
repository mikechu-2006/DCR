#!/bin/bash
#SBATCH -p debug
#SBATCH -J radius_smoke
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o logs/radius_smoke_%j.out
#SBATCH -e logs/radius_smoke_%j.err
#
# 30-minute debug job: GPU acceptance checks + tiny extraction smoke before the
# two real jobs start.  Fails fast on code bugs.
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=${DCR_PYTHON:-$HOME/.conda/envs/DCR/bin/python}
ROOT=results/s512l_attention_radius_20261205
mkdir -p "$ROOT/checks_smoke" logs
$PY -c "import torch;print('[smoke] torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
$PY scripts/radius_checks.py --ckpt "$ROOT/old_s512l/checkpoints/best.pt" \
  --legacy-module "$ROOT/code_ref/full_chart_encoder_legacy.py" \
  --out "$ROOT/checks_smoke" --device cuda --sample-charts 6 2>&1 | tee logs/radius_checks_smoke.log
$PY scripts/extract_full_chart_embed.py --ckpt "$ROOT/old_s512l/checkpoints/best.pt" \
  --upper-window 512 --out-dir "$ROOT/emb_smoke" --device cuda \
  --batch-size 2 --num-workers 4 --limit-charts 6 --splits val 2>&1 | tee logs/radius_extract_smoke.log
echo "[smoke] DONE $(date +%F' '%T)"
