# VSRG benchmark ablation — status

Completed 2026-11-26 01:16 (local 8-core run; HPC CPU job was repeatedly cancelled
by another process on the same account).

Main table + paired deltas: summary_ablation.md, paired_delta.csv
Raw calibration output: eval/ (summary.csv, metrics.json, per_group.csv, oof.parquet, candidates/)
Per-arm randommerge models: models/{A0D,A17D,A20D}-full.pt; predictions: pred/{A0D,A17D,A20D}.parquet
Detailed protocol/buckets: docs/benchmark_attr_ablation.md
