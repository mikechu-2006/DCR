# DCR

DCR estimates the difficulty of unseen osu!mania 4K charts from their note and timing data. It pretrains 16 s and 60 s chart encoders with data2vec, fine-tunes them on within-player accuracy comparisons, and combines their chart scores with ordinary chart metadata.

[Course report (PDF)](Report.pdf) · [Full reproduction guide](docs/reproduction.md) · [Beta checkpoints](https://huggingface.co/mikechu2006/DCR-beta)

## Main results

The test set holds out both players and beatmap sets. All methods use the same 838,959 comparisons over 1,357 charts. Ratings are the Sunny and MinaCalc scores.

| Method | Record NLL ↓ | ρ<sub>lw</sub> ↑ | Direction accuracy ↑ |
|---|---:|---:|---:|
| Sunny | 0.5863 | 0.6083 | 73.20% |
| MinaCalc (MSD) | 0.6204 | 0.5015 | 68.37% |
| osu! star rating | 0.6431 | 0.3930 | 64.29% |
| CM3P+metadata | 0.6339 | 0.4148 | 64.98% |
| CM3P+metadata+ratings | 0.5680 | 0.5871 | 71.92% |
| **DCR+metadata** | **0.5232** | **0.6527** | **74.59%** |
| DCR+metadata+ratings | 0.5147 | 0.6647 | 75.23% |

## Reproduce

### Train from the osu! dumps

The full workflow downloads the six public score snapshots, reconstructs the fixed-180 split and chart cache, pretrains the 16 s and 60 s encoders, fine-tunes them, fits the readout heads and baselines, and evaluates the report. See the [full guide](docs/reproduction.md) for environment setup, chart revision recovery and the individual stages.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-gpu.txt
bash scripts/reproduce_training.sh all
```

### Verify the table on CPU

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py --output /tmp/dcr-main.json
```

This refits calibration on validation and recomputes the table from the bundled predictions and ordinal records. Build the report with `make -C report/paper pdf` using TeX Live and `latexmk`.

## Repository layout

- `data2vec_main/` contains the encoder, training code and model configurations.
- `scripts/` contains the data, training, baseline, and evaluation entry points.
- `manifests/` and `results/report/` contain chart provenance and the portable evaluation artifacts.
- `report/paper/` contains the LaTeX source. The [research archive](legacy/README.md) is on `dev` and in the local workspace.
