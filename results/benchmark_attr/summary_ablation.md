# VSRG Dan Benchmark ablation: a0d vs a17d vs a19d vs a20d (isotonic 5-fold)

Protocol: 1,382 benchmark charts (VSRG-DanEstimation-Benchmark), per-arm
linear_extra fitted on the 453,406 randommerge pairs (fit-all, lambda=1e-3,
+msd/sunny extras), benchmark inference, then 5-fold chart-group LOCV
isotonic calibration (same folds for all runs; chart-group bootstrap 2000 for
CIs). Lower MAE is better.

| run | channels | MAE (isotonic) | 95% CI | RMSE | Spearman | Kendall |
|---|---:|---:|---|---:|---:|---:|
| A0D  | 8  | 0.4947 | [0.4654, 0.5273] | 0.7680 | 0.8444 | 0.7059 |
| A17D | 17 | 0.4472 | [0.4206, 0.4748] | 0.6914 | 0.8539 | 0.7197 |
| A19D | 19 | 0.4435 | [0.4163, 0.4728] | 0.7040 | 0.8553 | 0.7210 |
| A20D | 20 | 0.4396 | [0.4130, 0.4677] | 0.6832 | 0.8564 | 0.7229 |
| RM_L (CM3P legacy +ext) | - | 0.4216 | [0.3965, 0.4481] | 0.6440 | 0.8652 | 0.7332 |
| D2V_L (old 8ch D2V) | - | 0.4527 | [0.4270, 0.4821] | 0.6983 | 0.8534 | 0.7185 |
| M1_L (CM3P MLP +ext) | - | 0.7411 | [0.6810, 0.8054] | 1.4485 | 0.8437 | 0.6957 |
| sunny (external ref) | - | 0.3367 | [0.3155, 0.3587] | 0.5376 | 0.9060 | 0.7914 |

Paired chart-group bootstrap (2000 resamples; negative delta = first run better):

| comparison | delta MAE | 95% CI | P(delta<0) |
|---|---:|---|---:|
| A20D - A0D  | -0.0551 | [-0.0759, -0.0367] | 1.000 |
| A17D - A0D  | -0.0475 | [-0.0649, -0.0307] | 1.000 |
| A19D - A17D | -0.0037 | [-0.0207, +0.0138] | 0.681 |
| A20D - A19D | -0.0040 | [-0.0191, +0.0120] | 0.674 |
| A20D - A17D | -0.0076 | [-0.0243, +0.0099] | 0.810 |
| A19D - A0D  | -0.0512 | [-0.0711, -0.0319] | 1.000 |
| A19D - RM_L | +0.0219 | [-0.0017, +0.0465] | 0.036 |
| A19D - D2V_L| -0.0092 | [-0.0287, +0.0109] | 0.834 |
| A20D - RM_L | +0.0180 | [-0.0052, +0.0429] | 0.065 |
| A17D - RM_L | +0.0256 | [+0.0025, +0.0491] | 0.016 |
| A0D - D2V_L | +0.0420 | [+0.0259, +0.0587] | 0.000 |
| A20D - D2V_L| -0.0131 | [-0.0322, +0.0051] | 0.922 |
| A17D - D2V_L| -0.0055 | [-0.0238, +0.0111] | 0.729 |

Per-family MAE (isotonic): rc n=1246 A0D 0.4302 / A17D 0.3956 / A19D 0.3874 /
A20D 0.3842; ln n=102 1.2393 / 1.0808 / 1.0640 / 1.0371; course n=34 0.6263 /
0.4404 / 0.6398 / 0.6782 (noisy).

## Reading

1. Same direction as the ACC-rank protocol, but the split of credit differs:
   a0d -> a17d (add tempo/beat/bar) buys most of the Dan-MAE gain (-0.0475 of
   -0.0551); adding SV (a19d) and kiai (a20d) only improves -0.0037 / -0.0040
   respectively (both n.s.; -0.0076 combined).
   On the DCR ACC pairwise rank-NLL the SV/kiai group carried almost the whole
   a20d gain. This asymmetry is itself a leakage warning: the SV/kiai benefit on
   ACC looks more player-behaviour / style specific than label-agnostic difficulty.
2. Mapset-disjoint training has a measured cost on Dan MAE: A0D (8ch,
   mapset-disjoint) is 0.042 worse than the old D2V_L 8ch baseline (significant);
   adding structured channels recovers most (A20D vs D2V_L -0.013, n.s.).
3. A20D is now close to the CM3P legacy RM_L reference (+0.018, n.s.) and better
   than D2V_L (-0.013, n.s.); still clearly worse than the external sunny
   signal reference, as expected for chart-only models.
4. Single seed per arm. The a0d/a17d/a20d arms are encoder runs from the D
   protocol (single split seed); the benchmark training rows (randommerge)
   are the same for all arms.
