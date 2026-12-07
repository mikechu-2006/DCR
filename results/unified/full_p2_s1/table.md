# Full P2 (new chart) unified rank-metric table

Generated 2026-11-27 from `results/unified/full_p2_s1/metrics_common.json`.

## Methodology

**Full P2**: pair-random 70/30 split of the full pairbest table
(`data/processed/step1_full_pairbest_p2_s1.parquet`: train 1,328,533 / test 569,543 rows),
charts split into 5 disjoint folds (greedy min-load on train rows). Frozen-content linear
heads are fitted on TRAIN rows whose charts are outside the scored fold, so every chart is
scored by a head that never saw it in training; test rows are never used for fitting. Fixed
signals need no fit. Test evaluation uses one common chart universe for every method:
18,492 test charts (20,827-chart score universe; 118 charts without a frozen content vector),
566,630 test records, 16,823 players with >= 2 charts, **22,950,653 within-player test
comparisons**. `pair`, `record`, `macro` NLL follow docs/metrics.md: per comparison /
per (player segment, chart) record / per player segment. The scale beta of
q = sigmoid(beta*(d_j - d_i)) is fitted on the **train** split under the same convention and
frozen for test (no test-set rescaling). Per-player Spearman(d, loss) is l-weighted by charts
played (min_l = 10), plus macro. Higher score = harder chart.

Content-head fitting uses a seeded uniform sample of 2,000,000 train comparisons per fold
(out of ~80M eligible per fold) for speed; the test metric uses all 22,950,653 comparisons.
`rules` is the poster "Sunny + MinaCalc" baseline: a linear head on z-scored
[msd_overall, sunny_star] fitted on the same train sample.

## Main table (test, beta fitted on train and frozen)

| method | pair NLL | record NLL | macro NLL | beta (pair) | beta (record) | beta (macro) | spearman_lw | spearman_macro | test charts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CM3P + external linear** | **0.57623** | **0.58108** | **0.59614** | 1.006 | 1.022 | 1.086 | **0.5656** | **0.5496** | 18492/18492 |
| CM3P linear (l1e-3) | 0.61709 | 0.62414 | 0.64319 | 0.961 | 0.934 | 0.860 | 0.4378 | 0.4054 | 18492/18492 |
| data2vec a20d + external linear † | 0.55815 | 0.56590 | 0.58824 | 1.023 | 1.020 | 1.074 | 0.5899 | 0.5669 | 18492/18492 |
| data2vec a20d linear † | 0.57489 | 0.58497 | 0.61278 | 1.011 | 0.984 | 0.939 | 0.5414 | 0.5061 | 18492/18492 |
| Sunny | 0.60676 | 0.60869 | 0.60828 | 0.767 | 0.793 | 0.939 | 0.5436 | 0.5447 | 18492/18492 |
| Sunny + MinaCalc linear (rules) | 0.60682 | 0.60882 | 0.60836 | 1.023 | 1.058 | 1.256 | 0.5438 | 0.5450 | 18492/18492 |
| Daniel | 0.62267 | 0.62582 | 0.63007 | 0.599 | 0.612 | 0.680 | 0.4903 | 0.4809 | 18492/18492 |
| MSD overall | 0.62636 | 0.62974 | 0.63381 | 0.164 | 0.166 | 0.183 | 0.4664 | 0.4570 | 18492/18492 |
| osu! star | 0.63878 | 0.64150 | 0.64427 | 0.529 | 0.532 | 0.615 | 0.4040 | 0.3985 | 18492/18492 |

† **Transductive upper bound, not a clean P2 number.** The data2vec encoder
(`chart_content_d2v_a20d_prod.parquet`) was pretrained on all charts, including the P2 test
charts, so d2v rows are excluded from the headline ranking. The clean rows are CM3P, the
fixed signals and `rules`.

## Diagnostic: NLL at beta = 1 (pair convention)

| method | pair NLL at beta=1 | pair NLL (fitted beta) | delta |
|---|---:|---:|---:|
| MSD overall | 1.19473 | 0.62636 | +0.5684 |
| Daniel | 0.64346 | 0.62267 | +0.0208 |
| star | 0.66904 | 0.63878 | +0.0303 |
| Sunny | 0.61235 | 0.60676 | +0.0056 |
| rules | 0.60685 | 0.60682 | +0.0000 |
| CM3P + external linear | 0.57623 | 0.57623 | 0.0000 |
| data2vec + external linear † | 0.55818 | 0.55815 | 0.0000 |

Fixed signals carry a large uncalibrated scale; trained heads are already near their native
scale (|delta| < 0.001), except the raw MSD differences, which saturate the sigmoid
(beta = 0.164; beta = 1 is worse than random: 1.19 > log 2).

## External 扩展（2026-11-27 追加）

P2 没有端到端 DCR/E1 臂（需要 GPU 在 P2 split 上重训），所以外部信号扩展只能加在
冻结内容线性头与固定信号上。扩展集 = msd_overall + sunny_star + log_length + OD
（log_length = log(hit_length 秒)；另测 log_n = log(1+n_notes) 作长度代理）。
`*_post` 是在已有分数上做的 post-hoc 线性堆叠（权重在 train 上按 BT NLL 拟合后冻结），
不是重新联合拟合的内容头；`rules4` 是 external-only 的联合拟合。

| method | pair NLL | record NLL | macro NLL | beta(pair) | spearman_lw |
|---|---:|---:|---:|---:|---:|
| CM3P + external（msd+sunny，原表） | 0.57623 | 0.58108 | 0.59614 | 1.006 | 0.5656 |
| CM3P + external + log_length + OD（post-hoc） | 0.57596 | 0.58084 | 0.59599 | 1.022 | 0.5664 |
| CM3P + external + log_n + OD（post-hoc） | 0.57576 | 0.58084 | 0.59701 | 1.021 | 0.5653 |
| data2vec + external + log_length + OD（post-hoc）† | 0.55783 | 0.56560 | 0.58749 | 1.020 | 0.5911 |
| rules（msd+sunny，原表） | 0.60682 | 0.60882 | 0.60836 | 1.023 | 0.5438 |
| rules（msd+sunny+log_n+OD） | 0.60553 | 0.60776 | 0.60850 | 1.023 | 0.5426 |

读法：P2 上 external 扩展的增益很小（CM3P −0.0003~−0.0005，rules −0.0013），
与 randommerge legacy L0→L3 的量级一致；P2 的 external 结论不改变原表排名。

## Key reads

- The best **clean** full-P2 method is **CM3P + external linear, pair NLL 0.57623**; the
  ranking is stable for this method under record (0.58108) and macro (0.59614).
- data2vec + external (0.55815) is better but transductive, so it cannot be quoted as a
  clean new-chart result.
- **Convention flips the tail of the table**: CM3P linear beats Daniel under pair
  (0.61709 vs 0.62267) but loses under macro (0.64319 vs 0.63007); Sunny/rules overtake
  MSD/star only after the macro reweighting.
- Full P2 is a different player/chart universe from full P4 and 1k P2; **absolute NLL is
  not comparable across protocols** — only within-table method ranking is meaningful.

## Reproduce

~~~bash
# 1. P2 split (once)
python scripts/step1_pairbest_resplit.py \
  --in data/processed/step1_full_pairbest.parquet \
  --out-prefix data/processed/step1_full_pairbest_p2 --seeds 1 --force

# 2. chart-disjoint content scores + fixed signals (~4 min/fold, 20 min total)
python scripts/make_full_p2_scores.py \
  --out results/unified/full_p2_s1/scores.parquet --fit-pairs 2000000

# 3. rules baseline (Sunny + MinaCalc linear)
python scripts/add_rules_column.py \
  --scores results/unified/full_p2_s1/scores.parquet \
  --split-table data/processed/step1_full_pairbest_p2_s1.parquet --fit-pairs 2000000

# 4. unified metric on the common chart set
python scripts/rank_metric_suite.py \
  --split-table data/processed/step1_full_pairbest_p2_s1.parquet \
  --calib-split train --test-split test \
  --scores results/unified/full_p2_s1/scores.parquet \
  --out results/unified/full_p2_s1/metrics_common.json \
  --out-csv results/unified/full_p2_s1/metrics_common.csv \
  --calib-pairs 5000000 --common
~~~

Deliverables in this directory: `scores.parquet` (20,827 charts x 9 score columns),
`scores.meta.json`, `scores.rules.json`, `metrics.json` / `metrics.csv` (own coverage,
identical to the common run here), `metrics_common.json` / `metrics_common.csv`, `build.log`.
