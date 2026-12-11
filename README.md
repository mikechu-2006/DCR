# DCR

**Chart difficulty estimation for osu!mania 4K**

DCR learns to rank unseen charts from their notes and timing. It pretrains 16 s and 60 s chart encoders with data2vec, fine-tunes them on within-player accuracy comparisons, and combines their predictions with chart metadata.

[Report](Report.pdf) · [Model weights](https://huggingface.co/mikechu2006/DCR-beta) · [Reproduction guide](docs/reproduction.md)

## Results

The fixed-180 test set holds out players and beatmap sets. Every method is evaluated on the same 838,959 comparisons across 1,357 charts. Ratings refers to the Sunny and MinaCalc scores.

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

1. **CPU evaluation.** Recompute the table from the bundled predictions and ordinal evaluation records.

   ```bash
   python -m pip install -r requirements.txt
   OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py
   ```

2. **Forward pass from checkpoints.** Run the two DCR encoders and their saved readout heads on the validation and test charts, then recompute the table. Follow the [checkpoint download and evaluation instructions](docs/reproduction.md#2-forward-pass-from-checkpoints).

The encoder source is in [data2vec_main/](data2vec_main/), the evaluation inputs are in [results/report/](results/report/), and the report source is in [report/paper/](report/paper/).
