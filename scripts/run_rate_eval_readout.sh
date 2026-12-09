#!/usr/bin/env bash
# 10-seed B readout for start vs rate_mix, then the paired player-cluster bootstrap.
set -euo pipefail
cd /data/disk2/home/wchu663/DCR
P=/data/disk2/home/wchu663/venvs/dcr/bin/python
R=results/l512_rate_pretrain
rm -f "$R/EVAL_READOUT_DONE" "$R/paired_rate_mix.json"
echo "[readout] fit start=$(date -Is)"
"$P" scripts/fit_radius_readout_matrix.py \
  --emb-root "$R/emb" --radii start,rate_mix --epochs ep00 \
  --out-dir "$R/readout" --arms B --seeds 0,1,2,3,4,5,6,7,8,9 \
  --epochs-readout 10 --sched-epochs 10 --patience 99 \
  --max-pairs 2000000 --device cpu --threads 10
echo "[readout] bootstrap start=$(date -Is)"
"$P" scripts/paired_bootstrap_scores.py \
  --score "start=$R/readout/start/ep00/B/ensemble/scores_val.parquet,$R/readout/start/ep00/B/ensemble/scores_test.parquet" \
  --score "rate_mix=$R/readout/rate_mix/ep00/B/ensemble/scores_val.parquet,$R/readout/rate_mix/ep00/B/ensemble/scores_test.parquet" \
  --ref start --reps 2000 --out "$R/paired_rate_mix.json"
echo "[readout] bootstrap results:"
cat "$R/paired_rate_mix.json"
echo READOUT_DONE > "$R/EVAL_READOUT_DONE"
echo "[readout] DONE $(date -Is)"
