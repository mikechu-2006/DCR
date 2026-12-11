# Reproduce the DCR main results

Run the commands from the repository root in Bash with a Python 3.11 virtual environment. Both evaluation paths report the seven rows in §5.3 of the [report](../Report.pdf).

## 1. CPU evaluation from the released scores

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py --output runs/report-cpu/metrics.json
```

By default the evaluator reads `results/report/chart_scores.csv` and `results/report/evaluation_records.csv.gz`. It calibrates each model on validation and computes the test metrics. This path needs neither checkpoints nor chart downloads. Add `--ablations` to evaluate the extra columns in the released score table.

## 2. Forward pass from checkpoints

### Prepare the input files

```bash
python -m pip install -r requirements.txt
python scripts/prepare_data.py --out-dir runs/report-data
```

The data preparation script reads the evaluation cohort from the repository and downloads its 1,450 validation and 1,357 test chart bodies from the osu! chart endpoint. It verifies each file against the published checksum and writes the inputs below.

| Output in `runs/report-data/` | Contents |
|---|---|
| `osu/<beatmap_id>.osu` | Chart bodies used by both encoders |
| `charts.csv` | Chart IDs and expected revision checksums |
| `baseline_scores.csv` | Split, chart metadata, and the released Sunny, MinaCalc, osu! star and CM3P scores |
| `evaluation_records.csv.gz` | Fixed-180 player-segment groups and ordinal results for CPU evaluation |

The forward run uses the released metadata and baseline predictions to reconstruct §5.3. It reruns the two DCR branches. Chart parsing, rasterisation and windowing occur during the forward pass using each encoder's configuration.

Add `--osu-dir data/osu_cache` to reuse a local cache, and pass the same argument to the forward program. Add `--offline` to prepare with local files only. Missing files and checksum mismatches are reported in `unresolved_charts.csv`. The pinned chart checksums agree with the September 1 and November 5, 2026 snapshot metadata. To recover historical revisions, download a dated `*_osu_files.tar.bz2` from the [official osu! data index](https://data.ppy.sh/) and pass the local archive path with `--chart-archive`. The option can be repeated. Preparation completes when all 2,807 chart bodies match.

### Download the weights and run both encoders

Install PyTorch for your hardware. This example uses the Linux CUDA 12.4 wheel. The forward program also accepts `--device cpu`.

```bash
python -m pip install huggingface_hub
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

hf download mikechu2006/DCR-beta \
  --revision 2ef95691f0cfd86919a96720a865fc631f439223 \
  manifest.json {ft16,ft60-selected}/encoder.pt \
  {ft16,ft60-selected}/head_s{0,1,2,3,4}/head_p2.pt --local-dir runs/DCR-beta

python scripts/reproduce_from_ckpt.py --bundle runs/DCR-beta \
  --data-dir runs/report-data --device cuda --out-dir runs/report-forward
```

Each branch includes one encoder and five saved readouts. The forward program checks their hashes, scores every chart window, and writes `ft16.csv`, `ft60-selected.csv` and the evaluation-ready `chart_scores.csv`. Use `--batch-windows 1` if GPU memory is limited. Small numerical differences can arise across devices and PyTorch builds. [DCR checkpoints](https://huggingface.co/mikechu2006/DCR-beta).

### Evaluate the regenerated scores on CPU

```bash
OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py \
  --scores runs/report-forward/chart_scores.csv \
  --split runs/report-data/evaluation_records.csv.gz \
  --output runs/report-forward/metrics.json
```

The evaluator pools the two DCR branch scores using validation-only normalisation and fits the metadata weights and probability scale on validation. The definitions, test comparisons and metrics are shared with the released-score path.

### Rebuild the evaluation records from official score dumps

The default preparation copies the released records. To rebuild them from scratch, run the following with Bash, curl, tar and bzip2 available. The command downloads and extracts the six public dumps under `runs/report-data/raw/` and writes intermediate tables under `runs/report-data/processed/`. It reuses archives already in `--dump-dir`. [Official osu! data index](https://data.ppy.sh/).

```bash
python scripts/prepare_data.py --from-score-dumps --out-dir runs/report-data
```

| Snapshot date | osu!mania score exports |
|---|---|
| 2026-07-13 | Random 10,000 |
| 2026-08-01 | Random 10,000 |
| 2026-09-01 | Random 10,000, top 1,000, top 10,000 |
| 2026-11-05 | Random 10,000 |

The preprocessing keeps normal-speed Classic 4K plays, deduplicates plays across snapshots, and removes accounts with fewer than 20 eligible plays. It groups each account's plays into 180-day segments. For each segment and chart it keeps the best visible accuracy if there are at least two recorded attempts and the best accuracy is in `(90%, 99.5%]`. The fixed player and beatmap assignments then produce 406,798 train, 39,367 validation and 102,782 test records. Preparation checks the shared evaluation coverage and exports only ordinal validation and test records. Supply `--score-split PATH.parquet` to reuse an already rebuilt split.
