# Ep08 unified 10-seed readout (sched10 / val-best)

Protocol: 10 MLP seeds (0-9), cosine LR schedule of 10 epochs, no early stop (patience 99), val-best epoch; frozen ep08 encoders; test record NLL at val-beta. Ensemble = chart-wise mean of 10 head scores, beta refit on val.

## Per-head (10 seeds) and ensemble

| unit | head mean | SD | var | min | max | ensemble test | ens val | best_ep |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| l128/B | 0.550006 | 0.001933 | 3.74e-06 | 0.547156 | 0.553222 | 0.545671 | 0.559338 | [1, 10, 1, 10, 10, 3, 9, 6, 7, 2] |
| l128/BD3z | 0.548626 | 0.002146 | 4.60e-06 | 0.545581 | 0.553064 | 0.545632 | 0.558881 | [10, 9, 6, 10, 10, 4, 8, 6, 10, 5] |
| l512/B | 0.544323 | 0.001897 | 3.60e-06 | 0.542137 | 0.546904 | 0.540711 | 0.560711 | [3, 8, 6, 3, 2, 4, 6, 6, 5, 1] |
| l512/BD3z | 0.544247 | 0.002610 | 6.81e-06 | 0.541617 | 0.548927 | 0.539748 | 0.562461 | [3, 7, 6, 1, 4, 4, 6, 8, 1, 1] |

## Paired contrasts (test record; negative = first/second arm better)

| contrast | per-head mean | per-head SD | #heads<0 | ensemble | 95% CI (ensemble) |
|---|---:|---:|---:|---:|---|
| l128: BD3z-B (test record) | -0.001380 | 0.002137 | 7/10 | -0.000039 | [-0.000552, 0.000459] |
| l512: BD3z-B (test record) | -0.000076 | 0.001325 | 5/10 | -0.000963 | [-0.001389, -0.000533] |
| B: L512-L128 (test record) | -0.005683 | 0.002854 | 10/10 | -0.004960 | [-0.006109, -0.003872] |
| BD3z: L512-L128 (test record) | -0.004379 | 0.003854 | 9/10 | -0.005884 | [-0.007168, -0.004711] |

## Notes

- Per-head SD is the SD of the 10 single-head test records (ddof=1); the ensemble is not the mean of the records and is expected to be lower.
- Seeds are paired across arms and radii (same init and pair-shuffle stream per seed), so the per-head deltas are paired.
- l128/B: val-test head Spearman = -0.018
- l128/BD3z: val-test head Spearman = 0.115
- l512/B: val-test head Spearman = 0.358
- l512/BD3z: val-test head Spearman = 0.042
