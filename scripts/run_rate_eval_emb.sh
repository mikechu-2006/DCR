#!/usr/bin/env bash
# Whole-chart embedding extraction for the two arms of the rate experiment.
# start = ep10 checkpoint, rate_mix = extended ep03 (epoch02.pt).  Both are
# written with the same original-speed manifest so the readout is paired.
set -euo pipefail
cd /data/disk2/home/wchu663/DCR
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/l512_rate_pretrain
M=data/processed/full_chart_segments.parquet
rm -f "$R/EVAL_EMB_DONE"
for pair in "start:$R/start/epoch09.pt" "rate_mix:$R/rate_mix/checkpoints/epoch02.pt"; do
  arm=${pair%%:*}
  ckpt=${pair#*:}
  echo "[emb] arm=$arm ckpt=$ckpt start=$(date -Is)"
  "$P" scripts/extract_full_chart_embed.py --ckpt "$ckpt" --upper-window 512 \
    --manifest "$M" --out-dir "$R/emb/$arm/ep00" --device cuda \
    --batch-size 4 --num-workers 3
done
echo EMB_DONE > "$R/EVAL_EMB_DONE"
echo "[emb] DONE $(date -Is)"
