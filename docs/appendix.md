# Reproduce the appendix experiments

Run the [main data and chart stages](reproduction.md) first. The saved [appendix reference outputs](../results/report/reference/) and [pilot summaries](../results/report/pretraining_pilot/) are useful for checking a rerun.

## Pretraining-target pilot

The pilot uses the earlier H4c cohort and a separate validation calibration subset. Its reconstruction and data2vec arms start from the same weights and use the same pre-convolution masking, SSL window plan and downstream budget.

```bash
export PYTHONPATH="$PWD/data2vec_main:$PWD"
pilot=runs/report-objective-pilot
osu="${DCR_OSU_DIR:-data/osu_cache}"
cfg=data2vec_main/configs/audio_style_a20.yaml
h4c="$pilot/h4c_s1.parquet"
mkdir -p "$pilot"

python scripts/make_h4c_splits.py --seeds 1 --out-prefix "$pilot/h4c" \
  --pretrain-out "$pilot/pretrain_ids.txt" --summary "$pilot/h4c_summary.json"
python scripts/step0d_fetch_osu.py --ids-file manifests/appendix_charts.csv.gz \
  --out-dir "$osu" --state "$pilot/chart_fetch.json"
python scripts/report_chart_cache.py --manifest manifests/appendix_charts.csv.gz --osu-dir "$osu"
python scripts/prepare_a20d_objective_ablation.py --split-table "$h4c" \
  --candidate-ids data2vec_main/splits/h4c/pretrain_ids.txt \
  --meta data/processed/beatmap_meta_full.csv --osu-dir "$osu" --out "$pilot/prep"

for objective in recon data2vec; do
  arm=recon
  target=(--target-stats "$pilot/prep/target_stats.json")
  if [ "$objective" = data2vec ]; then arm=d2v; target=(); fi
  ssl="$pilot/pretrain/$arm"
  ft="$pilot/ft/$arm"
  mkdir -p "$ssl"
  python -m d2v_main.train --objective "$objective" --mask-before-conv --mask-seed 0 --seed 0 \
    --ids-file "$pilot/prep/clean_ids.txt" --plan "$pilot/prep/plan/seed0.jsonl" \
    --init-backbone "$pilot/prep/init/seed0.pt" --config "$cfg" --osu-dir "$osu" \
    --export-backbone "$ssl/backbone.pt" --log-every 50 --save-every 0 --num-workers 6 \
    --device cuda --out-dir "$ssl" "${target[@]}"

  python scripts/step2_chart_encoder.py --task rank --loss bt --pool mean --freeze none \
    --rank-weighting pair --config "$cfg" --split-table "$h4c" --osu-dir "$osu" \
    --init-backbone "$ssl/backbone.pt" --window-sec 16 --frame-hz 100 \
    --windows-per-chart 4 --max-windows 24 --players-per-batch 4 --charts-per-player 6 \
    --pair-views 1000000 --snapshot-pair-views 300000 --patience 0 --eval-every 0 --save-every 0 \
    --export-checkpoint last --log-every 50 --lr-encoder 5e-5 --lr-head 5e-4 \
    --bf16 --device cuda --seed 0 --head-seed 0 --skip-final-export --out-dir "$ft"
  for budget in 300k 1m; do
    ckpt="$ft/last.pt"
    if [ "$budget" = 300k ]; then ckpt="$ft/views_300000.pt"; fi
    python scripts/step2_chart_encoder.py --task rank --score-only --config "$cfg" \
      --checkpoint "$ckpt" --checkpoint-kind last --split-table "$h4c" \
      --rank-weighting pair --osu-dir "$osu" --max-windows 24 --score-splits val \
      --repeat-eval 2 --eval-diff-tol 1e-6 --device cuda --seed 0 \
      --out-dir "$pilot/ft_score/$arm/seed0/$budget"
  done
done

for arm in random recon d2v; do
  ckpt="$pilot/pretrain/$arm/backbone.pt"
  if [ "$arm" = random ]; then ckpt="$pilot/prep/init/seed0.pt"; fi
  cache="$pilot/probe/$arm/windows"
  head="$pilot/probe/$arm/linear"
  python scripts/precompute_window_vectors.py --init-backbone "$ckpt" --config "$cfg" \
    --split-table "$h4c" --osu-dir "$osu" --splits train,val --max-windows 24 \
    --batch-charts 16 --device cuda --out-dir "$cache"
  python scripts/probe_frozen_window_vectors.py --window-cache "$cache" --split-table "$h4c" \
    --pool meanl2 --fit-pairs 2000000 --lam 1e-3 --device cpu --out-dir "$head"
  mkdir -p "$pilot/ft_score/$arm/seed0/probe"
  cp "$head/d_meanl2_val.parquet" "$pilot/ft_score/$arm/seed0/probe/d_val.parquet"
done

for budget in probe 300k 1m; do
  arms=recon,d2v
  if [ "$budget" = probe ]; then arms=random,recon,d2v; fi
  python scripts/eval_a20d_objective_ablation.py --root "$pilot" --split-table "$h4c" \
    --stage pilot --budget "$budget" --arms "$arms" --calib val_cal --split val_gate
done
```

## Weighting, readout seeds and Dan grades

The main evaluator with `--ablations` produces the alternate weightings and paired comparisons. The reference seed file includes the extra 60 s heads used to estimate between-seed spread. Refit those heads with the 60 s endpoint window cache, the same readout arguments and seeds 5–9. The [FLOPs script](../scripts/f180_window_flops.py) documents the analytic formula and measured throughput basis.

The 39-chart Dan correlation takes columns `sunny_star`, `dan`, `b_pair` and `records_raw` from [the overlap table](../results/report/reference/dan_overlap_charts.csv). Apply `pandas.DataFrame.corr(method="spearman")` to those columns. The original chart-selection and fitting code is in [analyze_vsrg_overlap_oracle.py](../scripts/analyze_vsrg_overlap_oracle.py) and [analyze_vsrg_oracle_weighting.py](../scripts/analyze_vsrg_oracle_weighting.py). The chart catalog comes from the [VSRG Dan Estimation Benchmark](https://github.com/LeoBlackMT/VSRG-DanEstimation-Benchmark).
