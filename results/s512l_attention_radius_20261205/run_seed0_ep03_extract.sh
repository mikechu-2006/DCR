#!/bin/bash
# Extract seed-0 ep03 embeddings for E1b (both radii, old checkpoints copied in).
set -eo pipefail
cd "$HOME/DCR"
R=results/s512l_attention_radius_20261205
PY="$HOME/.conda/envs/DCR211/bin/python"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "[extract0] host=$(hostname) start=$(date +%Y-%m-%d_%H:%M:%S)"
for r in l128 l512; do
  OUT="$R/emb/$r/s0/ep03"
  if [ -f "$OUT/manifest.json" ]; then echo "[extract0] skip $r"; continue; fi
  CKPT="$R/pretrain/$r/s0/checkpoints/epoch02.pt"
  $PY scripts/extract_full_chart_embed.py --ckpt "$CKPT" --out-dir "$OUT" \
    --device cuda --batch-size 4 --num-workers 6 2>&1 | tee "$R/logs/extract_$r-s0-ep03.log"
done
echo "[extract0] DONE $(date +%Y-%m-%d_%H:%M:%S)"
