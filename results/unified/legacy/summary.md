# Legacy multiseed experiments under the unified rank metric

Generated: 2026-11-27T21:03:58

## What this is

The existing 1k and randommerge P2/P4 multiseed experiments are re-scored with one consistent metric implementation, `scripts/rank_metric_suite.py` (not modified for this sweep). For every per-chart difficulty score and every seed, the engine reports pairwise Bradley-Terry NLL under three equal-weight conventions, the sigmoid scale beta fitted on the TRAIN split under each convention and frozen for the test split, and per-player Spearman(d vs loss) summaries (l-weighted by charts played, macro, Fisher-z, min_l = 10).

Engine call used for every primary run (verbatim):

```
python scripts/rank_metric_suite.py --split-table <split parquet> \
  --calib-split train --test-split test --scores <score parquet> \
  --out <metrics.json> --out-csv <metrics.csv> --calib-pairs 5000000
```

## Methodology

- **pair** NLL: every within-player chart comparison weighs the same.
- **record** NLL: every (player segment, chart) record weighs the same (players with more charts do not dominate).
- **macro** NLL: every player segment weighs the same.
- **beta**: MLE of q = sigmoid(beta * (d_j - d_i)) on the calibration split under the same convention; frozen for the test split. The primary tables use the TRAIN-fitted beta. The in-sample beta run (calibration = test) is a **labelled diagnostic only**; it is not a valid out-of-sample number and is never used in the primary tables.
- **spearman_lw**: per-player Spearman(d, -loss) weighted by charts played; **spearman_macro**: unweighted mean; **spearman_fisher_l3**: Fisher-z mean with (l - 3) weights. Players with fewer than 10 charts are skipped.
- Scores per chart: the legacy 7-signal table plus `msd_overall` (joined from the wide signal table). Randommerge HPC arms use `signals_all.parquet` (the combined table has all 7 legacy signals; the per-arm `signals.parquet` only keeps 4 of them).

## Coverage of the sweep

| protocol       | seeds   |   n_seeds | calib_split   |   test_rows |   test_pairs_all |   calib_players |   n_methods |   charts_scored |   records_scored |   players_scored |
|:---------------|:--------|----------:|:--------------|------------:|-----------------:|----------------:|------------:|----------------:|-----------------:|-----------------:|
| 1k-p2          | 1-5     |         5 | train         |       32971 |          1124179 |            1019 |           8 |            4625 |            32889 |              908 |
| 1k-p4          | 1-5     |         5 | train         |       17569 |           791078 |             617 |           8 |            2116 |            17915 |              378 |
| randommerge-p2 | 1-5     |         5 | train         |      136350 |          3615390 |           12088 |           8 |           17093 |           134018 |             8073 |
| randommerge-p4 | 1-5     |         5 | train         |       70838 |          2205007 |            7103 |           8 |            7274 |            72928 |             3561 |

Every protocol has 5 seeds (s1-s5). `calib_split` is `train` for all primary runs. Chart/record coverage is the count of charts/records actually scored by each method on the test split.

### 1k-p2

Family `1k`; 5 seeds; primary = train-fitted beta.

| method | pair NLL | record NLL | macro NLL | beta (pair) | beta (record) | beta (macro) | sp_lw | sp_macro |
|---|---|---|---|---|---|---|---|---|
| CM3P linear (l1e-3) | 0.6173 ± 0.0032 | 0.6236 ± 0.0024 | 0.6309 ± 0.0028 | 0.653 | 0.635 | 0.615 | 0.4409 ± 0.0058 | 0.4203 ± 0.0049 |
| CM3P + external linear | 0.5819 ± 0.0035 | 0.5882 ± 0.0028 | 0.5927 ± 0.0045 | 0.889 | 0.877 | 0.907 | 0.5435 ± 0.0054 | 0.5316 ± 0.0047 |
| CM3P + external MLP | 0.5693 ± 0.0032 | 0.5791 ± 0.0022 | 0.5945 ± 0.0024 | 0.855 | 0.829 | 0.827 | 0.5447 ± 0.0067 | 0.5219 ± 0.0048 |
| CM3P MLP h64 L2 | 0.6175 ± 0.0028 | 0.6234 ± 0.0022 | 0.6320 ± 0.0025 | 0.651 | 0.631 | 0.598 | 0.4332 ± 0.0060 | 0.4139 ± 0.0074 |
| Daniel | 0.6316 ± 0.0021 | 0.6350 ± 0.0017 | 0.6340 ± 0.0052 | 0.481 | 0.474 | 0.493 | 0.5017 ± 0.0032 | 0.4978 ± 0.0026 |
| MSD overall | 0.6402 ± 0.0021 | 0.6434 ± 0.0018 | 0.6430 ± 0.0058 | 0.124 | 0.121 | 0.125 | 0.4484 ± 0.0041 | 0.4418 ± 0.0023 |
| star | 0.6612 ± 0.0018 | 0.6639 ± 0.0015 | 0.6631 ± 0.0044 | 0.332 | 0.316 | 0.326 | 0.3250 ± 0.0051 | 0.3179 ± 0.0065 |
| Sunny | 0.6320 ± 0.0023 | 0.6365 ± 0.0020 | 0.6367 ± 0.0061 | 0.532 | 0.516 | 0.530 | 0.5071 ± 0.0039 | 0.5013 ± 0.0035 |

(NLL is 5-seed mean ± std; beta and Spearman are 5-seed means. The per-player Spearman values do not depend on the convention, so one column set is shown.)

### 1k-p4

Family `1k`; 5 seeds; primary = train-fitted beta.

| method | pair NLL | record NLL | macro NLL | beta (pair) | beta (record) | beta (macro) | sp_lw | sp_macro |
|---|---|---|---|---|---|---|---|---|
| CM3P linear (l1e-3) | 0.6320 ± 0.0042 | 0.6355 ± 0.0055 | 0.6414 ± 0.0085 | 1.125 | 1.094 | 1.078 | 0.4233 ± 0.0132 | 0.4014 ± 0.0187 |
| CM3P + external linear | 0.5922 ± 0.0084 | 0.5957 ± 0.0053 | 0.5977 ± 0.0054 | 1.080 | 1.057 | 1.087 | 0.5340 ± 0.0096 | 0.5251 ± 0.0107 |
| CM3P + external MLP | 0.5847 ± 0.0076 | 0.5885 ± 0.0036 | 0.5945 ± 0.0066 | 1.072 | 1.016 | 0.983 | 0.5349 ± 0.0125 | 0.5170 ± 0.0120 |
| CM3P MLP h64 L2 | 0.6520 ± 0.0079 | 0.6514 ± 0.0085 | 0.6529 ± 0.0098 | 1.053 | 0.999 | 0.928 | 0.4094 ± 0.0209 | 0.3914 ± 0.0248 |
| Daniel | 0.6356 ± 0.0075 | 0.6381 ± 0.0056 | 0.6421 ± 0.0070 | 0.502 | 0.493 | 0.539 | 0.4975 ± 0.0094 | 0.4950 ± 0.0115 |
| MSD overall | 0.6432 ± 0.0059 | 0.6457 ± 0.0043 | 0.6491 ± 0.0038 | 0.129 | 0.125 | 0.137 | 0.4440 ± 0.0084 | 0.4411 ± 0.0122 |
| star | 0.6612 ± 0.0087 | 0.6641 ± 0.0075 | 0.6643 ± 0.0087 | 0.339 | 0.327 | 0.356 | 0.3302 ± 0.0277 | 0.3224 ± 0.0297 |
| Sunny | 0.6354 ± 0.0096 | 0.6391 ± 0.0073 | 0.6421 ± 0.0061 | 0.552 | 0.535 | 0.583 | 0.5050 ± 0.0102 | 0.5008 ± 0.0072 |

(NLL is 5-seed mean ± std; beta and Spearman are 5-seed means. The per-player Spearman values do not depend on the convention, so one column set is shown.)

### randommerge-p2

Family `randommerge`; 5 seeds; primary = train-fitted beta.

| method | pair NLL | record NLL | macro NLL | beta (pair) | beta (record) | beta (macro) | sp_lw | sp_macro |
|---|---|---|---|---|---|---|---|---|
| CM3P linear (l1e-3) | 0.6237 ± 0.0011 | 0.6250 ± 0.0007 | 0.6289 ± 0.0020 | 1.053 | 1.133 | 1.232 | 0.4448 ± 0.0016 | 0.4419 ± 0.0038 |
| CM3P + external linear | 0.5838 ± 0.0014 | 0.5834 ± 0.0006 | 0.5856 ± 0.0033 | 1.624 | 1.779 | 2.000 | 0.5626 ± 0.0015 | 0.5596 ± 0.0024 |
| CM3P + external MLP | 0.5889 ± 0.0011 | 0.5977 ± 0.0013 | 0.6176 ± 0.0035 | 1.232 | 1.271 | 1.248 | 0.5133 ± 0.0025 | 0.4889 ± 0.0021 |
| CM3P MLP h64 L2 | 0.6181 ± 0.0010 | 0.6218 ± 0.0007 | 0.6298 ± 0.0025 | 0.973 | 1.026 | 1.089 | 0.4488 ± 0.0010 | 0.4371 ± 0.0037 |
| Daniel | 0.6354 ± 0.0011 | 0.6358 ± 0.0004 | 0.6332 ± 0.0010 | 0.641 | 0.696 | 0.840 | 0.4324 ± 0.0015 | 0.4320 ± 0.0020 |
| MSD overall | 0.6361 ± 0.0013 | 0.6373 ± 0.0002 | 0.6353 ± 0.0009 | 0.179 | 0.191 | 0.223 | 0.4236 ± 0.0012 | 0.4223 ± 0.0030 |
| star | 0.6461 ± 0.0011 | 0.6455 ± 0.0005 | 0.6402 ± 0.0007 | 0.640 | 0.716 | 0.960 | 0.3868 ± 0.0029 | 0.3945 ± 0.0031 |
| Sunny | 0.6056 ± 0.0014 | 0.6012 ± 0.0006 | 0.5925 ± 0.0021 | 0.960 | 1.076 | 1.296 | 0.5381 ± 0.0012 | 0.5454 ± 0.0020 |

(NLL is 5-seed mean ± std; beta and Spearman are 5-seed means. The per-player Spearman values do not depend on the convention, so one column set is shown.)

### randommerge-p4

Family `randommerge`; 5 seeds; primary = train-fitted beta.

| method | pair NLL | record NLL | macro NLL | beta (pair) | beta (record) | beta (macro) | sp_lw | sp_macro |
|---|---|---|---|---|---|---|---|---|
| CM3P linear (l1e-3) | 0.6234 ± 0.0020 | 0.6251 ± 0.0034 | 0.6316 ± 0.0030 | 1.044 | 1.117 | 1.200 | 0.4449 ± 0.0089 | 0.4366 ± 0.0138 |
| CM3P + external linear | 0.5818 ± 0.0035 | 0.5824 ± 0.0032 | 0.5869 ± 0.0036 | 1.047 | 1.139 | 1.273 | 0.5640 ± 0.0059 | 0.5547 ± 0.0084 |
| CM3P + external MLP | 0.5873 ± 0.0057 | 0.5983 ± 0.0047 | 0.6223 ± 0.0047 | 1.324 | 1.326 | 1.269 | 0.5067 ± 0.0133 | 0.4714 ± 0.0148 |
| CM3P MLP h64 L2 | 0.6163 ± 0.0037 | 0.6207 ± 0.0041 | 0.6325 ± 0.0034 | 1.169 | 1.201 | 1.234 | 0.4561 ± 0.0080 | 0.4383 ± 0.0079 |
| Daniel | 0.6344 ± 0.0040 | 0.6356 ± 0.0018 | 0.6347 ± 0.0032 | 0.647 | 0.699 | 0.840 | 0.4361 ± 0.0051 | 0.4302 ± 0.0041 |
| MSD overall | 0.6354 ± 0.0036 | 0.6369 ± 0.0021 | 0.6372 ± 0.0025 | 0.181 | 0.192 | 0.223 | 0.4286 ± 0.0047 | 0.4226 ± 0.0054 |
| star | 0.6456 ± 0.0025 | 0.6457 ± 0.0025 | 0.6415 ± 0.0052 | 0.655 | 0.730 | 0.964 | 0.3887 ± 0.0054 | 0.3941 ± 0.0042 |
| Sunny | 0.6049 ± 0.0034 | 0.6012 ± 0.0017 | 0.5931 ± 0.0022 | 0.967 | 1.080 | 1.298 | 0.5405 ± 0.0019 | 0.5450 ± 0.0046 |

(NLL is 5-seed mean ± std; beta and Spearman are 5-seed means. The per-player Spearman values do not depend on the convention, so one column set is shown.)

## Validation against the legacy pipeline

The engine was rerun for 1k P2 seed 1 and 1k P4 seed 1 with `--calib-split test` (in-sample beta, diagnostic only) and compared with `results/p4_multiseed/summary.csv`.

| protocol   | method_label           |   engine_pair_nll |   legacy_summary_nll |   delta_vs_summary |   legacy_rank_eval_nll_all |   delta_vs_rank_all |
|:-----------|:-----------------------|------------------:|---------------------:|-------------------:|---------------------------:|--------------------:|
| 1k-p2      | CM3P + external linear |          0.582642 |             0.57673  |        0.00591224  |                   0.582642 |         1.11022e-16 |
| 1k-p2      | CM3P + external MLP    |          0.570028 |             0.565664 |        0.00436401  |                   0.570028 |         0           |
| 1k-p2      | CM3P linear (l1e-3)    |          0.61823  |             0.616269 |        0.00196083  |                   0.61823  |        -2.22045e-16 |
| 1k-p2      | CM3P MLP h64 L2        |          0.617615 |             0.616184 |        0.00143179  |                   0.617615 |        -6.66134e-16 |
| 1k-p2      | Sunny                  |          0.631185 |             0.62644  |        0.0047451   |                   0.631185 |        -5.55112e-16 |
| 1k-p2      | Daniel                 |          0.630849 |             0.625259 |        0.0055895   |                   0.630849 |         4.44089e-16 |
| 1k-p2      | star                   |          0.66105  |             0.660721 |        0.000328809 |                   0.66105  |        -1.11022e-16 |
| 1k-p4      | CM3P + external linear |          0.586792 |             0.58199  |        0.00480238  |                   0.586792 |        -1.11022e-16 |
| 1k-p4      | CM3P + external MLP    |          0.577566 |             0.574656 |        0.00291042  |                   0.577566 |         3.33067e-16 |
| 1k-p4      | CM3P linear (l1e-3)    |          0.627617 |             0.62702  |        0.000597759 |                   0.627617 |         0           |
| 1k-p4      | CM3P MLP h64 L2        |          0.63574  |             0.635456 |        0.000284117 |                   0.63574  |        -2.22045e-16 |
| 1k-p4      | Sunny                  |          0.63728  |             0.631675 |        0.00560509  |                   0.63728  |         1.11022e-16 |
| 1k-p4      | Daniel                 |          0.63612  |             0.63034  |        0.00577993  |                   0.63612  |         0           |
| 1k-p4      | star                   |          0.663243 |             0.662205 |        0.0010373   |                   0.663243 |         4.44089e-16 |

`results/p4_multiseed/summary.csv` stores the **strict-pairs** micro NLL (rank_eval `nll_strict_per_instance` / `nll_per_instance`; strict/all test comparisons = 1k-p2: 1,050,877 of 1,124,179; 1k-p4: 741,466 of 791,078), whereas the unified engine scores every test comparison. The literal delta against `summary.csv` is therefore dominated by the strict subset, not by a metric implementation difference: the engine's pair NLL equals rank_eval's **all-pairs** `nll_all_per_instance` to floating-point precision (max |delta| = 6.66e-16). The in-sample beta also agrees once the scale parameterization is accounted for (rank_eval reports beta on a standardized score scale, the engine on the raw score scale; the induced NLL is identical).

## Caveats

- **Primary numbers use the train-fitted beta.** The in-sample beta is a diagnostic and must not be reported as test performance.
- **Absolute NLL is not comparable across datasets/protocols.** The 1k and randommerge protocols have different player/chart universes and different test pair counts; only within-protocol ranking of methods is meaningful across protocols.
- The legacy `summary.csv` files used strict/ceiling-covered pairs and a standardized link scale; this sweep uses all test comparisons and the raw score scale in the engine, so absolute NLLs differ slightly from those summaries even for the same signal (see validation).
- Randommerge and 1k use different chart sets and player populations; `msd_overall` is the only external reference score in both.
- beta can hit the upper bound (1e3) for near-separable scores; the `beta_at_bound` flags in the per-seed CSV mark those cases.
- **Scope of this deliverable: core protocols only** (1k-p2, 1k-p4, randommerge-p2, randommerge-p4; 5 seeds each). Optional canon/audio/publication variants were only partially executed when the sweep was stopped on request because of machine load; their partial per-seed outputs are left on disk under `runs/` but are **excluded from every table here**.
- `results/randommerge_od_legacy` has per-chart signals only in `signals_pool.parquet` + per-signal parquets (no `signals.parquet`); its extra 453k-row runs were not part of the cheap optional set and are excluded.
- `results/randommerge_p2p4/p2loss_s1` contains only model checkpoints (`*.npz`, summary JSON), no per-chart signals, so it is excluded.

