#!/bin/bash
#SBATCH -p emergency_gpu
#SBATCH -J fcsmoke2
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/full_chart_smoke2_%j.out
#SBATCH -e logs/full_chart_smoke2_%j.err
set -euo pipefail
cd "$HOME/DCR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH="$HOME/DCR:$HOME/DCR/data2vec_main:$HOME/DCR/scripts"
PY=$HOME/.conda/envs/DCR/bin/python
ROOT=results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare
echo "[fcsmoke2] host=$(hostname) job=$SLURM_JOB_ID start=$(date +%F' '%T)"
rm -rf /tmp/fc_smoke2 && mkdir -p /tmp/fc_smoke2
$PY scripts/extract_full_chart_embed.py   --ckpt "$ROOT/s256g/s0/checkpoints/best.pt"   --out-dir /tmp/fc_smoke2/emb --batch-size 2 --num-workers 2 --device cuda   --limit-charts 12 --splits test
$PY - <<'PY'
import numpy as np
z=np.load('/tmp/fc_smoke2/emb/emb_test.npz')
print('keys', z.files)
print('ids', z['ids'].shape, 'z', z['z'].shape, 'zmean', z['zmean'].shape,
      'zg', z['zg'].shape if 'zg' in z.files else None)
print('mass', z['mass'][:5], 'ntok', z['ntok'][:5])
print('norm z', np.linalg.norm(z['z'],axis=1)[:3])
PY
$PY scripts/fit_linear_probe_full_chart.py   --emb-dir "$ROOT/d256/s0/post/emb" --out-dir /tmp/fc_smoke2/probe   --head mean --pool judgement --mode gaussian   --max-pairs 20000 --lam-grid 1e-3 --maxiter 20
echo "[fcsmoke2] DONE $(date +%F' '%T)"
