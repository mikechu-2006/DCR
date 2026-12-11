---
tags:
  - osu-mania
  - rhythm-games
  - data2vec
---

# DCR for osu!mania 4K

DCR predicts relative chart difficulty from note and timing data. Each branch pretrains a data2vec encoder on unlabelled charts, then a behaviour-trained readout estimates difficulty from within-player comparisons. The main prediction combines two window lengths and chart metadata.

| Directory | Encoder | Role |
|---|---|---|
| `ft16/` | Fine-tuned 16 s | Main system and matched controls |
| `ft60-selected/` | Validation-selected fine-tuned 60 s | Main system |
| `ft60/` | Fine-tuned 60 s endpoint | Matched-budget ablations |
| `ssl16/` | Frozen pretrained 16 s | Fine-tuning ablation |
| `ssl60/` | Frozen pretrained 60 s | Fine-tuning ablation |

Each branch has an `encoder.pt` and five `head_s*/head_p2.pt` files. `manifest.json` lists the sizes, SHA-256 hashes and any files still missing from this bundle. The weights use the native PyTorch checkpoint format with the original model config. Load them with the corresponding DCR source. [Source code and reproduction guide](https://github.com/mikechu-2006/DCR).

For inference, score all windows with each head, take the note-onset-weighted quadratic mean per head, then average the five chart scores. The main system combines the 16 s and validation-selected 60 s scores after scaling by their respective validation means. The final metadata stack and probability calibration are fitted to validation comparisons. The source repository provides the evaluation inputs, metrics, training configuration and report.

Training and evaluation use normal-speed osu!mania 4K. The prediction is a single score for relative chart difficulty under the report's player-comparison protocol.
