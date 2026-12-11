#!/usr/bin/env bash
# Fit the report models from the official osu!mania exports.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# != 1 || $1 == --help || $1 == -h ]]; then
  cat <<'HELP'
Usage: bash scripts/reproduce_training.sh STAGE

Stages in order: download, data, charts, pretrain, finetune, readouts, baselines, evaluate.
Use "all" to run every stage. "split" reuses the merged plays. "check-charts" checks the chart cache.
Set DCR_RUN_DIR for model outputs, DCR_DUMP_DIR for raw dumps, DCR_OSU_DIR for .osu files,
and DCR_DEVICE for the training device. See docs/reproduction.md for exact inputs and checks.
HELP
  exit 0
fi

py="${DCR_PYTHON:-python}"
run="${DCR_RUN_DIR:-runs/report-reproduction}"
raw="${DCR_DUMP_DIR:-data/raw/report}"
osu="${DCR_OSU_DIR:-data/osu_cache}"
device="${DCR_DEVICE:-cuda}"
processed="${DCR_PROCESSED_DIR:-data/processed}"
split="$processed/step1_h4c_fixed180_a995_split.parquet"
meta="$processed/beatmap_meta_full.csv"
pretrain_ids=data2vec_main/splits/h4c/pretrain_ids.txt
manifest=manifests/report_charts.csv.gz
config16=data2vec_main/configs/audio_style_a20.yaml
config60=data2vec_main/configs/audio_style_a20_60s.yaml
archive_names=(
  2026_07_13_performance_mania_random_10000
  2026_08_01_performance_mania_random_10000
  2026_09_01_performance_mania_random_10000
  2026_11_05_performance_mania_random_10000
  2026_09_01_performance_mania_top_1000
  2026_09_01_performance_mania_top_10000
)
export PYTHONPATH="$PWD/data2vec_main:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

download() {
  mkdir -p "$raw"
  local name archive
  for name in "${archive_names[@]}"; do
    archive="$raw/$name.tar.bz2"
    if [[ ! -f "$archive" ]]; then
      curl --fail --location --retry 3 "https://data.ppy.sh/$name.tar.bz2" -o "$archive.part"
      mv "$archive.part" "$archive"
    fi
    if [[ ! -f "$raw/$name/.extracted" ]]; then
      mkdir -p "$raw/$name"
      tar -xjf "$archive" -C "$raw/$name"
      touch "$raw/$name/.extracted"
    fi
  done
}

build_data() {
  local dirs=() name date file metadata i
  mkdir -p "$processed"
  local dates=(20260713 20260801 20260901 20261105)
  local merge_args=()
  if [[ "${DCR_REUSE_STEP0:-0}" != 1 ]]; then
    for name in "${archive_names[@]}"; do
      file=$(find -H "$raw/$name" -type f -name osu_scores_mania_high.sql -print -quit)
      if [[ -z "$file" ]]; then
        echo "Missing SQL under $raw/$name. Run the download stage first." >&2
        return 1
      fi
      dirs+=("$(dirname "$file")")
    done
    for i in "${!dates[@]}"; do
      date="${dates[$i]}"
      metadata="$processed/beatmap_meta_$date.csv"
      if [[ "$date" == 20260901 ]]; then metadata="$processed/beatmap_meta_random.csv"; fi
      "$py" scripts/step0_preprocess.py --dump-dir "${dirs[$i]}" --tag "rand_$date" \
        --out "$processed/step0_rand_$date.parquet" --meta-out "$metadata" \
        --work-dir "$processed/interim/rand_$date"
    done
    "$py" scripts/step0_preprocess.py --dump-dir "${dirs[4]}" --tag 1k \
      --out "$processed/step0_1k.csv" --meta-out "$processed/beatmap_meta_1k.csv" \
      --work-dir "$processed/interim/1k"
    "$py" scripts/step0_preprocess.py --dump-dir "${dirs[5]}" --beatmap-src "${dirs[4]}" \
      --tag 10k --out "$processed/step0_10k.parquet" --meta-out "$processed/beatmap_meta_10k.csv" \
      --work-dir "$processed/interim/10k"
  fi
  for i in "${!dates[@]}"; do
    date="${dates[$i]}"
    merge_args+=(--input "$processed/step0_rand_$date.parquet=$date")
  done
  "$py" scripts/step0_merge_snapshots.py "${merge_args[@]}" --out "$processed/step0_randommerge.parquet"
  "$py" scripts/step0_union_datasets.py \
    --play "$processed/step0_1k.csv=1k" --play "$processed/step0_10k.parquet=10k" \
    --play "$processed/step0_randommerge.parquet=randommerge" \
    --meta "$processed/beatmap_meta_20260713.csv=20260713" --meta "$processed/beatmap_meta_20260801.csv=20260801" \
    --meta "$processed/beatmap_meta_1k.csv=1k" --meta "$processed/beatmap_meta_10k.csv=10k" \
    --meta "$processed/beatmap_meta_random.csv=randommerge" --meta "$processed/beatmap_meta_20261105.csv=20261105" \
    --out "$processed/step0_full.parquet" --meta-out "$meta"
}

build_split() {
  "$py" scripts/step1_pairbest.py --tag full --in "$processed/step0_full.parquet" \
    --out "$processed/step1_full_pairbest" --no-csv
  "$py" scripts/step1_holdout_split.py --in "$processed/step1_full_pairbest.parquet" \
    --holdout-ids data2vec_main/splits/holdout/eval_ids.txt \
    --out-prefix "$processed/step1_h4c_base" --seeds 1 --player-frac 0.6 --bins 5 --val-chart-frac 0.1 --force
  "$py" scripts/step1_pairbest_fixed_window.py --in "$processed/step0_full.parquet" \
    --out "$processed/step1_full_pairbest_fixed180_a995.parquet" --window-days 180 \
    --max-best-acc 0.995 --acc-floor 0.90 --min-plays-per-player 20 --min-plays-per-pair 2 --no-csv
  "$py" scripts/h4c_denoise_data.py --split-only --processed-dir "$processed" --out "$processed/fixed180"
  cp "$processed/fixed180/split.parquet" "$split"

  "$py" - "$split" "$meta" "$pretrain_ids" "$manifest" <<'PY'
import sys
import numpy as np
import pandas as pd

split, meta, ssl, manifest = sys.argv[1:]
rows = pd.read_parquet(split)
counts = rows.split.value_counts().to_dict()
if counts != {"train": 406798, "val": 39367, "test": 102782}:
    raise SystemExit(f"Unexpected fixed-180 split: {counts}")
ids = set(pd.read_csv(manifest).beatmap_id)
pretrain = set(np.loadtxt(ssl, dtype=int))
test = rows.loc[rows.split == "test"]
sets = pd.read_csv(meta).set_index("beatmap_id").beatmapset_id
if not pretrain <= ids or not set(test.beatmap_id) <= ids:
    raise SystemExit("The chart manifest does not cover the SSL or test inputs.")
if set(sets.loc[sorted(pretrain)]) & set(sets.loc[sorted(set(test.beatmap_id))]):
    raise SystemExit("A test beatmap family appears in the pretraining manifest.")
print(f"{counts}, {len(pretrain)} pretraining charts, test families held out")
PY
}

check_charts() {
  local options=()
  if [[ "${DCR_ALLOW_REVISED_CHARTS:-0}" == 1 ]]; then options+=(--allow-revised); fi
  "$py" scripts/report_chart_cache.py --osu-dir "$osu" --unresolved "$run/unresolved_charts.csv" "${options[@]}"
}

download_charts() {
  if check_charts; then return; fi
  "$py" scripts/step0d_fetch_osu.py --ids-file "$run/unresolved_charts.csv" \
    --out-dir "$osu" --state "$run/chart_fetch.json"
  check_charts
}

pretrain() {
  check_charts
  local scale config
  for scale in 16 60; do
    config="$config16"
    if [[ "$scale" == 60 ]]; then config="$config60"; fi
    "$py" -m d2v_main.train --config "$config" --ids-file "$pretrain_ids" --osu-dir "$osu" \
      --epochs 20 --batch-size 16 --num-workers 6 --seed 0 --device "$device" \
      --log-every 50 --save-every 0 --out-dir "$run/pretrain-$scale"
    test -s "$run/pretrain-$scale/checkpoints/last.pt"
  done
}

finetune() {
  test -s "$run/pretrain-16/checkpoints/last.pt"
  test -s "$run/pretrain-60/checkpoints/last.pt"
  mkdir -p "$run/teacher"
  "$py" scripts/step2_teacher_signature.py --fit --train-table "$split" --tag f180 \
    --dim 8 --epochs 60 --device cpu --reference-players 64 --min-pairs 30 \
    --holdout-frac 0.2 --seed 0 --out "$run/teacher/signature.parquet" --json "$run/teacher/signature.json"
  local scale config budget=() bf16=()
  if [[ "$device" == cuda* ]]; then bf16=(--bf16); fi
  for scale in 16 60; do
    config="$config16"
    budget=(--pair-views 1000000 --snapshot-pair-views 300000 --eval-every 0)
    if [[ "$scale" == 60 ]]; then
      config="$config60"
      budget=(--pair-views 300000 --snapshot-views 50000,100000,150000,200000,250000,300000
        --snapshot-eval --eval-every 1000 --skip-final-export)
    fi
    "$py" scripts/step2_chart_encoder.py --task teacher --aux mean --teacher-dim 1 \
      --teacher-weight 1.0 --teacher-signature "$run/teacher/signature.parquet" \
      --init d2v --config "$config" --ckpt "$run/pretrain-$scale/checkpoints/last.pt" \
      --freeze topk --unfreeze-blocks 4 --align-aux-head --split-table "$split" --osu-dir "$osu" \
      --window-sec "$scale" --frame-hz 100 --windows-per-chart 4 --max-windows 24 \
      --players-per-batch 4 --charts-per-player 6 --rank-weighting pair "${budget[@]}" \
      --patience 0 --save-every 0 --export-checkpoint last --log-every 50 \
      --lr-encoder 5e-5 --lr-head 5e-4 "${bf16[@]}" --device "$device" --seed 0 \
      --no-save-optimizer --out-dir "$run/finetune-$scale"
    test -s "$run/finetune-$scale/views_300000.pt"
  done
}

readout_branch() {
  local branch="$1" scale="$2" cap="$3" ckpt="$4" seed
  test -s "$ckpt"
  "$py" scripts/embed_pretrained_windows.py --ckpt "$ckpt" --split-table "$split" \
    --osu-dir "$osu" --window-sec "$scale" --max-windows-by-split "train=$cap,val=0,test=0" \
    --batch-windows 16 --device "$device" --out-dir "$run/$branch/windows"
  for seed in 0 1 2 3 4; do
    "$py" scripts/fit_charthead_lp.py --ckpt "$ckpt" --win-dir "$run/$branch/windows" \
      --split-table "$split" --powers 2 --init random --seed "$seed" --steps 300 \
      --eval-every 10 --patience 80 --lr 1e-3 --wd 1e-4 --calibrate-val --threads 4 \
      --out-dir "$run/$branch/head_s$seed"
  done
}

readouts() {
  local selected
  selected=$("$py" - "$run/finetune-60/checkpoint_manifest.json" <<'PY'
import json
import math
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
records = json.loads(manifest.read_text())
snapshots = [(r["val_nll_raw"], key) for key, r in records.items()
             if key.startswith("views_") and math.isfinite(r.get("val_nll_raw", math.inf))]
if len(snapshots) != 6:
    raise SystemExit(f"Expected six finite 60 s validation snapshots, got {len(snapshots)}")
print(manifest.parent / (min(snapshots)[1] + ".pt"))
PY
)
  echo "60 s validation selected $selected"
  readout_branch ft16 16 24 "$run/finetune-16/views_300000.pt"
  readout_branch ft60 60 7 "$run/finetune-60/views_300000.pt"
  readout_branch ft60-selected 60 7 "$selected"
  readout_branch ssl16 16 24 "$run/pretrain-16/checkpoints/last.pt"
  readout_branch ssl60 60 7 "$run/pretrain-60/checkpoints/last.pt"
}

checkout_baseline() {
  local url="$1" directory="$2" revision="$3"
  if [[ ! -d "$directory/.git" ]]; then
    git clone "$url" "$directory"
    git -C "$directory" checkout --detach "$revision"
  fi
  if [[ "$(git -C "$directory" rev-parse HEAD)" != "$revision" ]]; then
    echo "$directory must be at $revision; see docs/reproduction.md." >&2
    return 1
  fi
}

baselines() {
  local cm3p="${DCR_CM3P_MODEL:-$run/cm3p-model}"
  mkdir -p "$run/baselines" external
  checkout_baseline https://github.com/LeoBlackMT/osumania_map_analyser external/osumania_map_analyser \
    448ed7c789af3d715acfb8370e41244cc3c00865
  checkout_baseline https://github.com/kangalio/minacalc-standalone external/minacalc-standalone \
    38687d1fc43994652e9808eae4e9d63b167bc27b
  checkout_baseline https://github.com/OliBomby/CM3P external/cm3p \
    546f2e2fb8cfbd868b4228e1881a3f39c168999f

  (cd external/minacalc-standalone
    mkdir -p build
    g++ -std=c++17 -O2 -shared -fPIC MinaCalc/MinaCalc.cpp API.cpp -o build/libminacalc.so
  )
  "$py" scripts/build_report_signals.py --split "$split" --osu-dir "$osu" --out "$run/baselines/signals.parquet"
  if [[ ! -f "$cm3p/model.safetensors" ]]; then
    "$py" - "$cm3p" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("OliBomby/CM3P", revision="26cc694", local_dir=sys.argv[1],
                  ignore_patterns=["*.parquet", "*.bin"])
PY
  fi
  "$py" - "$split" "$manifest" "$run/baselines/chart_ids.csv" <<'PY'
import sys
import pandas as pd
split, manifest, output = sys.argv[1:]
ids = pd.read_parquet(split, columns=["beatmap_id"]).beatmap_id
charts = pd.read_csv(manifest)
charts[charts.beatmap_id.isin(ids)].to_csv(output, index=False)
PY
  "$py" scripts/step0c_chart_content.py --source osu-dir --ids-file "$run/baselines/chart_ids.csv" \
    --model-repo "$cm3p" --osu-dir "$osu" --crop legacy --audio off --windows off \
    --mania-columns off --device "$device" --out "$run/baselines/cm3p_content.parquet"
  "$py" scripts/fit_cm3p_report_choice.py --split "$split" --meta "$meta" \
    --content "$run/baselines/cm3p_content.parquet" --signals "$run/baselines/signals.parquet" \
    --seeds 0,1,2,3,4 --cap 2000000 --out-dir "$run/baselines"
}

evaluate() {
  "$py" scripts/reproduce_report.py --split "$split" --readout-dir "$run" --meta "$meta" \
    --signals "$run/baselines/signals.parquet" --cm3p-scores "$run/baselines/cm3p_scores_sweep.parquet" \
    --export-scores "$run/chart_scores.csv"
  "$py" scripts/reproduce_report.py --split "$split" --scores "$run/chart_scores.csv" \
    --ablations --output "$run/metrics.json"
  "$py" scripts/plot_calibration_fixed180.py --split "$split" --scores "$run/chart_scores.csv" \
    --out-dir "$run" --figure "$run/calibration.pdf"
}

case "$1" in
  download) download ;;
  data) build_data; build_split ;;
  split) build_split ;;
  charts) download_charts ;;
  check-charts) check_charts ;;
  pretrain) pretrain ;;
  finetune) finetune ;;
  readouts) readouts ;;
  baselines) baselines ;;
  evaluate) evaluate ;;
  all) download; build_data; build_split; download_charts; pretrain; finetune; readouts; baselines; evaluate ;;
  *) echo "Unknown stage: $1. Run $0 --help." >&2; exit 2 ;;
esac
