#!/usr/bin/env bash
# Copy the repo essentials to the new HPC account and stage the ep10 checkpoint.
set -euo pipefail
cd /home/mikechu/Documents/Projects/DCR
HOST=dsaa2012_056@hpc2login.hpc.hkust-gz.edu.cn
SSH="ssh -o BatchMode=yes -o ServerAliveInterval=60"
DEST=/hpc2hdd/home/dsaa2012_056/DCR

echo "[sync] creating tree"
$SSH "$HOST" 'export PATH=/usr/local/bin:/usr/bin:/bin:$PATH; mkdir -p ~/DCR/data/processed ~/DCR/results/l512_rate_pretrain/start ~/DCR/results/l512_rate_pretrain/logs ~/DCR/logs'

echo "[sync] code dirs"
rsync -az -e "$SSH" --exclude '__pycache__' --exclude 'runs' \
  dcr scripts data2vec_main deploy "$HOST:$DEST/"

echo "[sync] manifests"
rsync -az -e "$SSH" \
  data/processed/full_chart_segments.parquet \
  data/processed/full_chart_rate_segments.parquet \
  data/processed/full_chart_rate_segments.summary.json \
  data/processed/step1_h4c_fixed180_a995_split.parquet \
  "$HOST:$DEST/data/processed/"

echo "[sync] osu_cache (tar stream)"
tar -C . -cf - data/osu_cache | $SSH "$HOST" "tar -C $DEST -xf -"

echo "[sync] checkpoint from the A6000 box"
ssh -p 10084 -o BatchMode=yes wchu663@121.12.5.46 'cat /data/disk2/home/wchu663/DCR/results/l512_rate_pretrain/start/epoch09.pt' \
  | $SSH "$HOST" "cat > $DEST/results/l512_rate_pretrain/start/epoch09.pt"

echo "[sync] verifying"
$SSH "$HOST" "export PATH=/usr/local/bin:/usr/bin:/bin:$PATH; cd $DEST && sha256sum results/l512_rate_pretrain/start/epoch09.pt data/processed/full_chart_segments.parquet; ls data/osu_cache | wc -l; du -sh data/osu_cache"
echo "[sync] DONE"
