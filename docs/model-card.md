---
tags:
  - osu-mania
  - rhythm-games
  - data2vec
  - dcr
---

# DCR for osu!mania 4K

**Complete checkpoint bundle.** This repository contains all five DCR branches used in the report. Each branch has an `encoder.pt` and five fitted `head_s*/head_p2.pt` readouts. The `manifest.json` lists every file size and SHA-256 hash; there are no missing branches.

DCR predicts relative chart difficulty from note and timing data. Each branch pretrains a data2vec encoder on unlabelled charts, then a behaviour-trained readout estimates difficulty from within-player comparisons. The main prediction combines two window lengths and chart metadata.

| Directory | Encoder | Five readouts | Role |
|---|---|---|---|
| `ft16/` | Fine-tuned 16 s | yes | Main system and matched controls |
| `ft60-selected/` | Validation-selected fine-tuned 60 s | yes | Main system |
| `ft60/` | Fine-tuned 60 s endpoint | yes | Matched-budget ablations |
| `ssl16/` | Frozen pretrained 16 s | yes | Fine-tuning ablation |
| `ssl60/` | Frozen pretrained 60 s | yes | Fine-tuning ablation |

The weights use the native PyTorch checkpoint format with the original model config. Load them with the corresponding DCR source. [Source code and reproduction guide](https://github.com/mikechu-2006/DCR).

## Scoring a branch

```bash
python scripts/score_hf_branch.py --bundle /path/to/DCR-beta --branch ft16 \
  --osu-dir data/osu_cache --ids 222593,263308 --device cpu --out /tmp/ft16.csv
```

The script checks that the branch's encoder and five heads are present. It scores every chart window, takes the note-onset-weighted quadratic mean per head, and averages the five chart scores. The output is the branch score before the metadata stack and probability calibration.

To regenerate both report predictors and evaluate the main table, use the checkpoint forward command in the [reproduction guide](reproduction.md).

## Verification

The uploaded weights reproduce the report's per-chart scores when applied to the original window caches:

| Branch | Report column | Max abs difference |
|---|---|---:|
| `ft16` | `dcr_16` | `4.3e-6` (2-chart CPU spot check) |
| `ft60` | `dcr_60_endpoint` | `2.2e-6` (1,357 charts) |
| `ft60-selected` | `dcr_60_selected` | `2.1e-6` (1,357 charts) |
| `ssl16` | `frozen_16` | `1.9e-6` (1,357 charts) |
| `ssl60` | `frozen_60` | `1.9e-6` (1,357 charts) |

Training and evaluation use normal-speed osu!mania 4K. The prediction is a single score for relative chart difficulty under the report's player-comparison protocol.
