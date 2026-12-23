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

New P4 experiments use [P4/SV35](docs/plans/2026-12-17_cnn_p4_sv35.md). The 35% SV exposure filter applies to train, validation and test, leaving 788,061 test comparisons. The report above and the [original CNN P4 experiments](docs/plans/2026-12-13_cnn_p4_main.md) retain their original 838,959 test comparisons.

The [CNN experiment index](docs/cnn_experiments.md) lists prior results, model aliases, checkpoint locations and commands to find reusable controls.

## Reproduce

### 1. CPU evaluation from the released scores

Use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py
```

### 2. Recompute the scores from checkpoints

Install PyTorch for your GPU and the Hugging Face CLI as shown in the [setup guide](docs/reproduction.md#2-forward-pass-from-checkpoints). From the repo root, run these commands in Bash.

```bash
python scripts/prepare_data.py --out-dir runs/report-data

hf download mikechu2006/DCR-beta \
  --revision 2ef95691f0cfd86919a96720a865fc631f439223 \
  manifest.json {ft16,ft60-selected}/encoder.pt \
  {ft16,ft60-selected}/head_s{0,1,2,3,4}/head_p2.pt --local-dir runs/DCR-beta

python scripts/reproduce_from_ckpt.py --bundle runs/DCR-beta \
  --data-dir runs/report-data --device cuda --out-dir runs/report-forward

OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py \
  --scores runs/report-forward/chart_scores.csv \
  --split runs/report-data/evaluation_records.csv.gz
```

Data preparation fetches the 2,807 pinned validation and test charts and writes the evaluation records and baseline table. The checkpoint program scores those charts and writes the same CSV format used by CPU evaluation. See the [reproduction guide](docs/reproduction.md) for chart cache reuse, historical chart revisions, and rebuilding the evaluation records from the six public osu! score dumps.

The encoder source is in [data2vec_main/](data2vec_main/), the evaluation inputs are in [results/report/](results/report/), and the report source is in [report/paper/](report/paper/).
