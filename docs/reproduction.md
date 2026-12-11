# Reproduce DCR from the osu! dumps

The full workflow builds the fixed-180 cohort, trains both data2vec encoders from random initialisation, fine-tunes them on behaviour, fits five readouts per branch, reruns the main baselines and regenerates the report metrics. Run the commands from the repository root on Linux. Python 3.11, CUDA with a BF16-capable GPU, Git, curl, tar with bzip2, Node.js and a C++17 compiler cover all stages.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-gpu.txt
export DCR_RUN_DIR=runs/report-reproduction
bash scripts/reproduce_training.sh --help
```

Each stage is a command in [reproduce_training.sh](../scripts/reproduce_training.sh), with its inputs and output paths in the source. Run the stages in order, or use `bash scripts/reproduce_training.sh all`. Use the same `DCR_RUN_DIR` for each stage. The script writes derived score tables under `data/processed/`, charts under `data/osu_cache/`, and training results under the run directory. `DCR_DUMP_DIR` and `DCR_OSU_DIR` override the raw dump and chart directories.

## 1. Download the score dumps and build fixed-180

```bash
bash scripts/reproduce_training.sh download
bash scripts/reproduce_training.sh data
```

The download command fetches these six archives from the [official osu! data index](https://data.ppy.sh/) and extracts them under `data/raw/report/`. It can also reuse the named archives already in that directory.

| Snapshot | Archives |
|---|---|
| 2026-07-13 | [mania random 10,000](https://data.ppy.sh/2026_07_13_performance_mania_random_10000.tar.bz2) |
| 2026-08-01 | [mania random 10,000](https://data.ppy.sh/2026_08_01_performance_mania_random_10000.tar.bz2) |
| 2026-09-01 | [mania random 10,000](https://data.ppy.sh/2026_09_01_performance_mania_random_10000.tar.bz2), [mania top 1,000](https://data.ppy.sh/2026_09_01_performance_mania_top_1000.tar.bz2), [mania top 10,000](https://data.ppy.sh/2026_09_01_performance_mania_top_10000.tar.bz2) |
| 2026-11-05 | [mania random 10,000](https://data.ppy.sh/2026_11_05_performance_mania_random_10000.tar.bz2) |

The data stage uses the September top-1,000 beatmap metadata for the legacy-only top-10,000 dump. It merges plays before creating fixed 180-day segments. It keeps Classic 4K plays at normal speed, applies the player and repeated-score filters, and keeps the best visible accuracy in `(90%, 99.5%]`. The historical H4c account/chart assignment supplies the split, with the held-out chart families excluded from pretraining.

The stage writes `data/processed/step1_h4c_fixed180_a995_split.parquet` and checks 406,798 train, 39,367 validation and 102,782 test records. It verifies that the [12,767-chart pretraining list](../data2vec_main/splits/h4c/pretrain_ids.txt) excludes every test beatmap family. Parquet file hashes can vary with the writer version. The reference split had SHA-256 `8b5f7816b930b4ca976c8552f62ae463544a84a9de4c2543a17517d50d18a710`.

The full play union merges consecutive player blocks to limit memory while preserving chronological order and duplicate handling. If all six per-dump tables are already present, run `DCR_REUSE_STEP0=1 bash scripts/reproduce_training.sh data` to resume at the merge stage. If the merged plays and metadata are already present, run `bash scripts/reproduce_training.sh split` to rebuild the fixed-180 split.

## 2. Recover the exact .osu chart bodies

```bash
bash scripts/reproduce_training.sh charts
```

The score dumps contain SQL tables. The chart stage uses the [chart manifest](../manifests/report_charts.csv.gz) to fetch the actual `.osu` files from `https://osu.ppy.sh/osu/<beatmap_id>`. The manifest pins the MD5 hashes of the 17,733 chart bodies used in the report, including the pretraining charts and all 1,357 evaluation charts. It preserves the original chart coverage when some charts in the raw behaviour split lacked an available chart file.

If a download serves a newer revision, recover the matching body from your own cache or the dated `*_osu_files.tar.bz2` archives at the [same official index](https://data.ppy.sh/). The helper scans file contents by checksum and writes only matching chart bodies into the cache. It accepts several `--archive` arguments.

```bash
mkdir -p data/raw/report
curl --fail --location --retry 3 \
  https://data.ppy.sh/2026_09_01_osu_files.tar.bz2 \
  -o data/raw/report/2026_09_01_osu_files.tar.bz2
python scripts/report_chart_cache.py --osu-dir data/osu_cache \
  --archive data/raw/report/2026_09_01_osu_files.tar.bz2 \
  --unresolved "$DCR_RUN_DIR/unresolved_charts.csv"
bash scripts/reproduce_training.sh check-charts
```

Try dates bracketing a chart revision if one archive leaves unresolved IDs. When all chart IDs are available but a specific revision cannot be recovered, `DCR_ALLOW_REVISED_CHARTS=1` allows a rerun with the available bodies. Any differences caused by the revised charts are part of that rerun.

## 3. Pretrain both encoders from random initialisation

```bash
bash scripts/reproduce_training.sh pretrain
```

This launches [data2vec training](../data2vec_main/d2v_main/train.py) for 20 epochs at batch size 16 and seed 0. The [16 s config](../data2vec_main/configs/audio_style_a20.yaml) and [60 s config](../data2vec_main/configs/audio_style_a20_60s.yaml) share the same chart list. The chart rasterizer uses 100 Hz frames and 20 channels for note onsets, hold state, releases and timing attributes. The convolutional stem produces 50 Hz features with width 512, followed by 12 Transformer layers. The student sees masked features. An EMA teacher reads the full window and supplies the top-six-layer contextual target. The training outputs are `pretrain-16/checkpoints/last.pt` and `pretrain-60/checkpoints/last.pt` under the run directory.

## 4. Fit the behaviour target and fine-tune

```bash
bash scripts/reproduce_training.sh finetune
```

The [teacher signature script](../scripts/step2_teacher_signature.py) fits the matrix-factorization target on the behaviour training split and writes `teacher/signature.parquet`. [Fine-tuning](../scripts/step2_chart_encoder.py) uses four sampled windows per chart, note-weighted window pooling, within-player Bradley–Terry comparisons and the auxiliary signature. It updates the top four encoder blocks and the training heads.

The 16 s report checkpoint is the 300,000-view snapshot from a run configured for one million views. The 60 s run scores six snapshots on validation through its 300,000-view endpoint. The main system chooses the lowest raw validation NLL among those snapshots. The report run selected the 250,000-view snapshot. The matched-budget ablation always uses both 300,000-view endpoints. Checkpoints, validation scores and the selection inputs are stored under `finetune-16/` and `finetune-60/`.

## 5. Extract features and fit the window readouts

```bash
bash scripts/reproduce_training.sh readouts
```

The [feature extractor](../scripts/embed_pretrained_windows.py) writes one cache each for train, validation and test per branch. Training uses at most 24 windows at 16 s or seven windows at 60 s. Validation and test use all windows. The [ChartHead fitter](../scripts/fit_charthead_lp.py) uses seeds 0–4, a 256-unit MLP and dropout 0.1. It fits the five independent heads with full-batch Adam, pair-weighted Bradley–Terry loss and validation selection. A head combines its window scores by the note-onset-weighted quadratic mean. The branch score is the mean across heads.

| Branch | Checkpoint | Used for |
|---|---|---|
| `ft16` | Fine-tuned 16 s snapshot | Main table and matched ablation |
| `ft60-selected` | Fine-tuned 60 s selected on validation | Main table |
| `ft60` | Fine-tuned 60 s endpoint | Matched ablation |
| `ssl16` and `ssl60` | Final pretrained checkpoints | Frozen-encoder controls |

Each branch writes `head_s0/` through `head_s4/`. Each head directory contains `head_p2.pt` and per-chart validation/test scores.

## 6. Fit baselines and evaluate the report

```bash
bash scripts/reproduce_training.sh baselines
bash scripts/reproduce_training.sh evaluate
```

The baseline stage clones the pinned [Sunny](https://github.com/LeoBlackMT/osumania_map_analyser), [MinaCalc](https://github.com/kangalio/minacalc-standalone) and [CM3P](https://github.com/OliBomby/CM3P) sources. It calculates both ratings at 1.0× and joins the star rating and chart duration from the score snapshots. CM3P uses the public [OliBomby/CM3P](https://huggingface.co/OliBomby/CM3P) weights at revision `26cc694`, audio disabled and legacy cropping. The stage fits the residual MLP on two million sampled training comparisons for each of five random seeds. Set `DCR_CM3P_MODEL` to an existing local copy of that model snapshot if available.

The evaluator uses the validation means to align the window scores, pools the two scales and fits the metadata and probability weights on validation. It writes `chart_scores.csv`, `metrics.json`, `calibration.csv` and `calibration.pdf` into the run directory. The metrics file contains the seven §5.3 rows, the §5.5 matched controls, alternate weighting metrics and paired account-bootstrap comparisons. It checks 1,450 covered validation charts and 1,357 test charts with 838,959 comparisons.

## Verify the published numbers on CPU

This path uses the repository's compact evaluation records and scored predictions. It recalibrates and evaluates without training.

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py --ablations --output /tmp/dcr-report.json
python scripts/plot_calibration_fixed180.py --out-dir /tmp/dcr-calibration \
  --figure /tmp/dcr-calibration/calibration.pdf
make -C report/paper pdf
```

The bundled ordinal records preserve the within-player order and ties. They contain split-local group codes and exclude raw accuracy, dates and osu! account IDs. The two original frozen-encoder bootstrap intervals are in [the reference log](../results/report/frozen_pool_intervals.log). The evaluator reproduces their point differences and uses a documented bootstrap seed for its own intervals.

Use [oracle_ceiling.py](../scripts/oracle_ceiling.py) for the appendix warm-start comparison. The appendix's pretraining-target pilot uses the paired-window plan and separate H4c validation split documented in [Appendix reproduction](appendix.md).

## Package the weights

After fitting the original-model or reproduction checkpoints, collect the encoders, five heads per branch, the model card and SHA-256 inventory.

```bash
python scripts/package_report_checkpoints.py --run-dir "$DCR_RUN_DIR" --out runs/hf-dcr
```

Use `--historical` for the original workspace layout. Use a dedicated model repository for the released files. [Model card](model-card.md).
