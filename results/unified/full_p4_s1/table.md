# Full P4 (H4c s1) unified rank-metric table

## Methodology

**Full P4 = H4c s1**: the full H4c `step1_h4c_s1.parquet` split table (train 546,289 / val 55,281 / test 136,670 rows) evaluated on the **136,670 test rows = 1,362 charts, 5,265 players with >=2 charts, 3,517,875 within-player test comparisons** (double cold start: new players + new charts). The pairwise Bradley-Terry NLL is computed with the unified engine `scripts/rank_metric_suite.py` under three equal-weight conventions (pair = one weight per comparison / record = per (player segment, chart) record / macro = per player segment). The scale beta of q = sigmoid(beta * (d_j - d_i)) is fitted **on the val split** under the *same* convention (408,557 val comparisons, 8,435 val players) and frozen for the test evaluation; beta is **never re-fitted or rescaled on test**. Higher score = harder chart; per-player Spearman uses d vs -loss with min_l = 10. Test coverage is identical for every method (1,362/1,362 charts; 135,601/136,670 records = 99.2%), so the full and common-chart test pair sets coincide.

Arm definitions: **1M** is the 1M-pair-views finetune budget (model seed 0); the **300k** rows are snapshots of the same trajectory; **D arm = a20d E1+E3** (ATTR a20d encoder, rank head + scalar teacher-mean auxiliary head, teacher-mean target built on train blocks only). **Linear** is the frozen full-window ATTR-content linear probe. **D_record** is a 1M D variant exported with record weighting (`rank_weighting: record`). The four `cm3p_*`/`d2v_*` heads and `rules` are fitted **here, on H4c train rows only** (content dims z-scored over train charts; `*_ext` appends z-scored msd+sunny; d = w.x; exact aggregated BT NLL; L2 lam = 1e-3). The **T_conv / T_patch** rows (added 2026-11-28) are the random-init H4c control: both use 20ch, the same 1M recipe (K=4 train windows, <=24 eval windows, batch 4 players x <=6 charts, lr 5e-5/5e-4, bf16, seed 0, no early stop, export last) and full FT (`--freeze none`). **T_conv** keeps the existing 3-conv a20d front-end; **T_patch** replaces it with non-overlapping 2-frame patches -> `Linear(40->512)` -> `LayerNorm`, leaving the trunk, sinusoidal PE, pooling, head and loss unchanged. `model.trunk_init_seed=0` makes the trunk/head init identical across the two arms, so only the stem differs. The 300k rows are snapshots of the same runs; neither arm uses pretraining.

**Headline ranking (content-only clean rows, pair NLL):** T_conv 0.568487 ~ D 0.568524 < D_record 0.571014 < cm3p_ext 0.571420 < C 0.572325 < Linear 0.580081 < A 0.589955 ~ T_patch 0.590017. Fixed signals: sunny 0.604485, rules 0.604690, daniel 0.618978, msd 0.625643, star 0.638602. **With the post-hoc external calibration added 2026-11-27 the D arm improves to pair 0.56301 (D_ext_len_od = msd+sunny+log_length+OD, recommended) and 0.56195 (D_ext5 = msd+sunny+log_n+log_length+OD, lowest but collinear); see the appended section.** The daggered d2v_* rows are transductive upper bounds (see caveats) and are excluded from the headline ranking. On the macro convention the clean order is C 0.582386 < T_conv 0.584131 < D 0.584270 < cm3p_ext 0.586051. T_conv (random-init 20ch a20d, no pretraining) ties D on pair/record (delta pair -3.7e-05, record +8.0e-05) and beats C on pair/record, while C still wins macro. T_conv also has the best content-only lw Spearman (0.5885), ahead of C (0.5779) and D (0.5718). The conv-free T_patch is 0.02153 worse than T_conv on pair NLL. The external Franks/StepMania row is reported separately below and excluded from this ranking (domain-shifted; pair NLL ~ log 2).

## Main table (test split, beta fitted on val and frozen)

| method | pair NLL | record NLL | macro NLL | beta (pair) | spearman_lw | spearman_macro | coverage |
|---|---:|---:|---:|---:|---:|---:|---|
| sunny | 0.604485 | 0.608345 | 0.611141 | 0.7144 | 0.5431 | 0.5362 | 1362/1362 charts |
| daniel | 0.618978 | 0.623641 | 0.628529 | 0.5435 | 0.4999 | 0.4868 | 1362/1362 charts |
| msd | 0.625643 | 0.629623 | 0.633714 | 0.1463 | 0.4685 | 0.4574 | 1362/1362 charts |
| star | 0.638602 | 0.640442 | 0.641416 | 0.4735 | 0.3980 | 0.3898 | 1362/1362 charts |
| rules | 0.604690 | 0.608621 | 0.611417 | 0.9802 | 0.5428 | 0.5351 | 1362/1362 charts |
| cm3p_linear | 0.623339 | 0.628474 | 0.636982 | 0.8279 | 0.4232 | 0.4074 | 1362/1362 charts |
| cm3p_ext | 0.571420 | 0.575989 | 0.586051 | 0.8894 | 0.5736 | 0.5640 | 1362/1362 charts |
| d2v_linear † | 0.573406 | 0.578355 | 0.592135 | 1.0400 | 0.5571 | 0.5435 | 1362/1362 charts |
| d2v_ext † | 0.548284 | 0.553072 | 0.568026 | 1.0128 | 0.6104 | 0.5997 | 1362/1362 charts |
| A | 0.589955 | 0.591773 | 0.602028 | 1.1303 | 0.5380 | 0.5307 | 1362/1362 charts |
| C | 0.572325 | 0.574830 | 0.582386 | 1.3855 | 0.5779 | 0.5716 | 1362/1362 charts |
| D | 0.568524 | 0.572126 | 0.584270 | 1.0907 | 0.5718 | 0.5612 | 1362/1362 charts |
| T_conv | 0.568487 | 0.572206 | 0.584131 | 1.3496 | 0.5885 | 0.5801 | 1362/1362 charts |
| T_patch | 0.590017 | 0.592715 | 0.601009 | 1.4750 | 0.5320 | 0.5263 | 1362/1362 charts |
| Linear | 0.580081 | 0.585856 | 0.602914 | 1.0250 | 0.5407 | 0.5247 | 1362/1362 charts |
| A_300k | 0.598281 | 0.602214 | 0.609031 | 0.8776 | 0.5253 | 0.5177 | 1362/1362 charts |
| C_300k | 0.577717 | 0.580993 | 0.585901 | 0.8464 | 0.5631 | 0.5529 | 1362/1362 charts |
| D_300k | 0.577203 | 0.580841 | 0.588251 | 0.9758 | 0.5539 | 0.5433 | 1362/1362 charts |
| T_conv_300k | 0.573373 | 0.578351 | 0.588496 | 1.0038 | 0.5626 | 0.5524 | 1362/1362 charts |
| T_patch_300k | 0.612569 | 0.613681 | 0.615119 | 1.0816 | 0.4774 | 0.4756 | 1362/1362 charts |
| D_record | 0.571014 | 0.575557 | 0.592810 | 1.3592 | 0.5723 | 0.5567 | 1362/1362 charts |

All rows: 135,601/136,670 test records evaluated; beta is fitted per convention, the column shows the pair-convention beta (record/macro betas are in `metrics.csv`). No beta hit its upper bound. Spearman is convention-independent. Coverage is identical across methods on test. † = not a clean full-P4 number (see caveats).

## DCR + external, added 2026-11-27 (post-hoc calibration)

The D arm above is **content-only** (no Sunny/MSD/OD at inference). The rows below add a
**post-hoc linear stack** on top of the frozen D score: d = w_D*z(D) + sum_k w_k*z(x_k),
weights fitted by pairwise BT NLL on the **val** split (408,315 comparisons) and frozen for
test; the D encoder and its 1M fine-tune are unchanged. Feature sets (chart-level, higher =
harder; z-scored over val charts):

- ext2 = msd_overall + sunny_star (old L0 external set)
- ext3 = ext2 + log_n, log_n = log(1+n_notes) (note-count length proxy)
- ext4 = ext3 + OD (the project's legacy L3 external set)
- ext_len = ext2 + log_length, log_length = log(hit_length seconds)
- ext_len_od = ext2 + log_length + OD  <-- requested set
- ext5 = ext4 + log_length (both length proxies) = the best raw variant; all D_ext* rows include
  msd_overall + sunny_star, so "DCR + log_n + log_length + OD" in the text means ext5.
- len_od_only = log_n + log_length + OD, **without** msd_overall/sunny_star (added on request).

| method (D + external) | pair NLL | record NLL | macro NLL | spearman_lw |
|---|---:|---:|---:|---:|
| **D_ext_len_od** (msd+sunny+log_length+OD) | **0.56301** | **0.56683** | **0.57705** | **0.5876** |
| D_ext4 (msd+sunny+log_n+OD) | 0.56305 | 0.56675 | 0.57723 | 0.5877 |
| D_ext5 (msd+sunny+log_n+log_length+OD = DCR+log_n+log_length+OD) | **0.56195** | **0.56562** | **0.57664** | **0.5886** |
| D_len_od_only (log_n+log_length+OD only, **no msd/sunny**) | 0.56577 | 0.56964 | 0.58155 | 0.5782 |
| D_ext_len (msd+sunny+log_length) | 0.56470 | 0.56833 | 0.57856 | 0.5838 |
| D_ext2 (msd+sunny) | 0.56470 | 0.56842 | 0.57851 | 0.5839 |
| D arm alone (no external) | 0.56852 | 0.57213 | 0.58427 | 0.5718 |

Joint refits of the frozen content models with the same ext4 set (content heads fitted on
TRAIN rows only, 2M-comparison sample): **cm3p_ext4 0.57038 / 0.57493 / 0.58516** (vs
cm3p_ext 0.57142), **d2v_ext4 0.54847 / 0.55291 / 0.56746** (vs d2v_ext 0.54828, transductive,
no gain), **rules4 0.60374** (vs rules 0.60469). The external extension is worth ~0.0009 for
CM3P and ~0.0010 for rules; the large gain is specific to stacking on D.

Weights for D_ext_len_od: D .860, msd .035, sunny .233, log_len -.038, OD .067. Full weights
and fit NLLs for all seven D_ext variants are in scores_ext.external.json and
last_pt_external_calibration.json.

**Checkpoint 内嵌（2026-11-28）**：本地 D 1M checkpoint
runs/d2v_e1_e3/h4c/a20d/train/D/s1/last.pt 已写入 external_calibration（ext5）与
external_calibration_variants（7 个变体），model/head/sig_head 张量逐位不变；
base sha 78218131…、新 sha a21245da…，sidecar 为 last.pt.external.json。
推理契约：特征 [D, msd, sunny, log_n, od, log_length] -> 用内嵌 mu/sd z-score -> 点乘权重。

**Caveat:** stack weights and the metric beta are both fitted on val (no separate calibration
block in H4c), so D_ext* has two small parameter sets fitted on 408k val comparisons. It is a
calibration result, not an end-to-end retrained arm; expect mild optimism.

## Standard-Transformer baseline, added 2026-11-28 (random init, no pretraining)

T_conv and T_patch isolate the front-end at a fixed 1M-pair-view budget. Both start from
random init and are fully fine-tuned; T_conv keeps the 3-conv a20d stem, T_patch replaces it
with a non-overlapping 2-frame linear patchify (`Linear(40->512) + LayerNorm`, no GELU/conv).
The trunk, sinusoidal PE, pooling, head and BT loss are identical, and `trunk_init_seed=0`
shares trunk/head init, so the stem is the only architectural difference.

- T_conv 1M: pair/record/macro **0.56849 / 0.57221 / 0.58413**, lw 0.5885, beta 1.350.
- T_patch 1M: **0.59002 / 0.59271 / 0.60101**, lw 0.5320, beta 1.475.
- Paired point delta (T_patch - T_conv): **+0.02153 / +0.02051 / +0.01688**, lw **-0.0565**.
- Budget trend: T_conv 0.57337 (300k) -> 0.56849 (1M), delta -0.00488; T_patch 0.61257 ->
  0.59002, delta -0.02255. The gap narrows from 0.03920 (300k) to 0.02153 (1M), so T_patch is
  still improving; this is a fixed-1M statement, not an asymptotic one.
- T_conv (random init) ties D (pretrained + teacher aux) on pair/record and beats C
  (pretrained, top-4 FT) on pair/record; C still wins macro. This is the clean
  20ch/H4c/rank-v1 counterpart of E1's H1b (pretrained top-4 vs random full FT, delta -0.0032,
  inconclusive). Note C/D use top-4 FT (D also adds the teacher aux), so T_conv vs C/D is not a
  recipe-matched pretraining comparison; the clean stem comparison is T_conv vs T_patch.
- Params: T_conv 38.84M vs T_patch 37.85M (stem+trunk, excl. head), a 0.99M / 2.5% difference.
  The patch arm has fewer parameters, but the 0.0215 gap is much larger than that and the trunk
  is identical; parameter count is reported, not controlled.
- Single seed (model 0, split s1). The comparison is paired on the same 3,517,875 test pairs;
  no seed or bootstrap CI is reported for this new pair of arms.

## External StepMania model: Franks et al. (2023), added 2026-11-28 (domain-shifted)

Model: `external/meatball/regressor.onnx`, the ONNX regressor shipped with
[bjfranks/Meatball](../../../external/meatball/README.md), based on Franks et al.,
*Ordinal Regression for Difficulty Estimation of StepMania Levels* (2023). It is
trained on StepMania `dance-single` charts and maps a 19-dim per-beat time series
to a scalar (higher = harder).

**Adapter (ours, not retrained):** osu!mania 4K `.osu` -> 19-dim StepMania-style
series with exactly the Meatball `data_point` layout (BPM/240, note-level one-hot,
progress, time/duration, delta, tap/hold/tail channels); holds -> HOLD_HEAD + TAIL;
columns 0..3 map 1:1 to StepMania panels; beat 0 at the first uninherited timing
point, snapped to 1/48 beat to absorb integer-ms timestamps; eight 60-beat windows
-> ONNX. No H4c labels are used. 1,534 val + 1,362 test charts scored (the 9 val
charts absent from `data/osu_cache` are skipped; test is complete).

| method | pair NLL | record NLL | macro NLL | beta (pair) | spearman_lw | coverage |
|---|---:|---:|---:|---:|---:|---|
| Franks (StepMania ONNX + osu!mania adapter) | 0.693837 | 0.693868 | 0.692838 | 0.0112 | -0.0945 | 1362/1362 charts |

log 2 = 0.693147: pair/record are at chance and slightly worse, macro is marginally
below log 2, and the per-player Spearman is negative (-0.0945). The raw score
saturates near the top of the StepMania ITG/DDRX scale for most H4c charts
(92/100 sampled test charts fall in 105-108), because osu!mania 4K is much denser
than StepMania dance-single. `nll_beta1` = 1.2192 (pair), 1.2168 (record),
1.2440 (macro): the val-fitted beta (0.0112) collapses the score to near zero,
which is why the calibrated NLL is ~log 2. **This is a domain-shift negative
result, not an osu!mania-trained baseline; do not rank it with the content-only
rows.**

**In-domain sanity check:** on the StepMania test chart `nekonabe.sm`, the same ONNX
model gives monotonic predictions with meter: Beginner 1 -> -3.82, Easy 2 -> 15.43,
Medium 6 -> 48.16, Hard 9 -> 70.12 (`scripts/test_meatball_stepmania.py`). So the
ONNX model and 19-dim features work on StepMania; the osu!mania saturation is the
domain shift, not a broken adapter.

## Diagnostic: NLL at beta = 1 (no scale calibration)

The engine also reports the NLL obtained by leaving beta = 1. The gap to the fitted-beta NLL shows how much of each score's apparent quality is a scale artefact.

| method | pair nll_beta1 | pair nll | pair delta | record nll_beta1 | macro nll_beta1 |
|---|---:|---:|---:|---:|---:|
| sunny | 0.608488 | 0.604485 | +0.0040 | 0.611612 | 0.610017 |
| daniel | 0.632451 | 0.618978 | +0.0135 | 0.636337 | 0.634041 |
| msd | 1.170508 | 0.625643 | +0.5449 | 1.156960 | 1.078483 |
| star | 0.668471 | 0.638602 | +0.0299 | 0.669887 | 0.659867 |
| rules | 0.604479 | 0.604690 | -0.0002 | 0.608240 | 0.611304 |
| cm3p_linear | 0.625738 | 0.623339 | +0.0024 | 0.631136 | 0.638812 |
| cm3p_ext | 0.570437 | 0.571420 | -0.0010 | 0.574319 | 0.583843 |
| d2v_linear † | 0.572383 | 0.573406 | -0.0010 | 0.578627 | 0.592349 |
| d2v_ext † | 0.548103 | 0.548284 | -0.0002 | 0.553337 | 0.567705 |
| A | 0.585746 | 0.589955 | -0.0042 | 0.590692 | 0.601945 |
| C | 0.571763 | 0.572325 | -0.0006 | 0.575620 | 0.585958 |
| D | 0.567756 | 0.568524 | -0.0008 | 0.572048 | 0.584541 |
| T_conv | 0.565491 | 0.568487 | -0.0030 | 0.570811 | 0.585193 |
| T_patch | 0.594464 | 0.590017 | -0.0044 | 0.596938 | 0.606147 |
| Linear | 0.579504 | 0.580081 | -0.0006 | 0.586123 | 0.603176 |
| A_300k | 0.597728 | 0.598281 | -0.0006 | 0.601071 | 0.606929 |
| C_300k | 0.577040 | 0.577717 | -0.0007 | 0.580200 | 0.584903 |
| D_300k | 0.577032 | 0.577203 | -0.0002 | 0.580355 | 0.587717 |
| T_conv_300k | 0.573338 | 0.573373 | -0.0000 | 0.578373 | 0.588386 |
| T_patch_300k | 0.613807 | 0.612569 | +0.0012 | 0.615141 | 0.617211 |
| D_record | 0.568359 | 0.571014 | -0.0027 | 0.575036 | 0.593830 |
| Franks | 1.219216 | 0.693837 | +0.5254 | 1.216788 | 1.244007 |

Delta = nll_beta1 - fitted-beta NLL (>0 means the fitted scale helps). The fixed signals need the largest corrections (msd: pair beta = 0.146, leaving beta = 1 costs +0.545 nats/comparison; sunny +0.004, daniel +0.013, star +0.030). Trained heads are already near the right scale (betas ~0.8-1.5; |delta| <= 0.005); one exception is A under the pair convention: its val-fitted beta (1.130) is worse on test than beta = 1, so the beta = 1 diagnostic is lower by 0.0042 — a val/test scale mismatch for that arm, not a better score. T_conv (-0.0030 pair) and T_patch (-0.0044 pair) show the same small negative delta: the val-fitted beta is slightly worse on test than beta = 1, again a scale diagnostic rather than a better score. Franks is the extreme case (beta 0.011; nll_beta1 1.219): its StepMania-scale score saturates, so beta collapses it to near zero and the calibrated NLL is still ~log 2.

## Mandatory validation: in-sample beta reproduction

Engine re-run with `--calib-split test --test-split test` on the four 1M arm score tables only (beta fitted in-sample on the test comparisons). Pair NLL must reproduce the official `behavior_arm_eval.py` numbers from `results/d2v_e1_e3/s1_summary.md`.

| method | engine pair NLL | official pair NLL | delta |
|---|---:|---:|---:|
| A | 0.584345464847 | 0.584342320894 | +3.144e-06 |
| C | 0.569901653872 | 0.569890863872 | +1.079e-05 |
| D | 0.567753217901 | 0.567747294575 | +5.923e-06 |
| Linear | 0.578372453851 | 0.578372371180 | +8.267e-08 |

All four deltas are <= 1.1e-5 (C is 1.08e-5, the rest <= 6e-6). The engine evaluates all 3,517,875 test comparisons, while the official runner reports the strict-pair set (3,517,702 comparisons, `n_strict`), which explains the residual ~1e-5. The same run reproduces `results/unified/_validate/metrics_insample.json` exactly. The new T_conv/T_patch exports also reproduce their score-only `nll_test_last` at beta = 1 exactly (0.565491 and 0.594464), confirming the val/test merge and score sign.

## Caveats

- **d2v_linear / d2v_ext are transductive upper bounds, not clean numbers.** They use `data/processed/chart_content_d2v_a20d_prod.parquet`, whose encoder was pretrained on ALL charts including the H4c holdout mapsets, so the content table has seen the test songs. They are kept for completeness but must not be compared with A/C/D/Linear/CM3P or the fixed signals, and they are excluded from the headline ranking claim. The clean content rows are `cm3p_linear`/`cm3p_ext` (frozen CM3P encoder, chart-clean).
- **Content-head fits use a seeded uniform sample of train comparisons.** Fitting on all 36.9M within-player comparisons costs ~9 min/head, so each head (`cm3p_linear`, `cm3p_ext`, `d2v_linear`, `d2v_ext`, `rules`) was fitted on a seeded uniform probability sample of **2,000,000 train comparisons (5.4% of 36,903,627-36,904,129)**; every within-player comparison was kept with probability 0.0542 (`content_fit_pairs_cap` / `comparison_sample_prob` in `scores_meta.json`). The test metric still uses **all** 3,517,875 test comparisons. This sampling affects only the fitted weights of these five heads and is documented in `scores_meta.json`.
- **D vs C changes sign across conventions.** Delta(D - C), negative = D better: pair -0.003802 (D better), record -0.002703 (D better), macro +0.001884 (C better). The E3-teacher gain over rank-only is thus convention-dependent: positive/marginal under comparison and record weighting, negative under per-player (macro) weighting; the s1 chart-cluster CI for D-C already crossed zero, so this is a small and weighting-sensitive effect.
- **Macro convention reweights players, not comparisons.** Macro NLL is +0.0157 vs pair NLL for D. Report the weighting you mean; the headline here is the full test-comparison (pair) set.
- **Full vs common charts.** Test coverage does not differ across methods (1,362/1,362 for all), so the common-chart run keeps the same test pair set. `--common` only drops 9 val charts that lack content/fixed scores, shrinking calibration from 408,557 to 408,315 comparisons (8,435 -> 8,434 val players); the largest NLL difference vs the headline table is 1.1e-5 (macro), < 1e-6 for most pair cells. Headline = full test comparisons (`metrics.json`); common = `metrics_common.json`.
- **CM3P content coverage.** `chart_content_cm3p_local.parquet` drops 5 charts with checksum_ok = False (1 of them in train); test coverage stays 1362/1362. CM3P/D2V heads use all 512 embedding dims. `rules` is the poster 'Sunny + MinaCalc' baseline: a linear head on z-scored [msd, sunny] only.
- **`star`** is taken from `data/processed/beatmap_meta_full.csv` (all 20,945 H4c charts).
- **Franks is a domain-shifted external model, not an osu!mania baseline.** The Meatball ONNX model was trained on StepMania dance-single; the 19-dim adapter is a format conversion, not a retrain. It saturates near the StepMania ceiling on dense osu!mania 4K charts, so P4 pair/record NLL is ~log 2 and lw Spearman is negative. A fair osu!mania comparison would require retraining a Franks-style encoder on H4c (new model, not the original).
- **Full-chart frozen probe (2026-11-29) is not in this table.** 冻结 a20d + 19,200-token 全曲滑窗的线性头是 0.583545 pair NLL，比 `Linear` 0.580081 差 +0.00346；block-diagonal 0.584292。负结果，不继续 full-chart fine-tune。详见 [docs/full_chart_probe.md](../../../docs/full_chart_probe.md)。
- **Track-collapse probe (2026-11-29) is also negative.** 把 24 窗当轨道、在 trunk 前平均：两两平均 0.586891（+0.00681），全塌缩 0.609037（+0.02896），cap 24 的全塌缩 0.609837。省 12× 计算的代价是 0.03 pair NLL，不值得。详见同文档 §2.5。
- **T_conv/T_patch are fixed-1M, single-seed, random-init arms.** T_patch is still improving at 1M (300k 0.61257 -> 1M 0.59002), so the 0.0215 pair gap to T_conv is a fixed-budget result, not a claim that a conv-free Transformer can never match a conv front-end. T_conv ties D on pair/record and beats C on pair/record while C wins macro; the 300k rows are the same trajectories. The two arms share trunk/head init via `trunk_init_seed=0`; params differ by 0.99M (2.5%).
- **Per-player Spearman** is not a proper scoring rule; it is a descriptive check. Intervals are not reported here (the engine emits point estimates); the official bootstrap CIs live in `results/d2v_e1_e3/s1_summary.md`.

## Reproduce

All commands from the repository root; timings on the 8-core / ~6 GB-free machine.

```bash
# 1. build scores (fixed signals + train-only linear heads + arm exports); 240.3 s
python scripts/make_full_p4_scores.py \
  --fit-pairs 2000000 --fit-seed 0 \
  --out results/unified/full_p4_s1/scores.parquet \
  --meta-out results/unified/full_p4_s1/scores_meta.json \
  --out-arms results/unified/full_p4_s1/scores_arms_1m.parquet

# 1b. add the random-init T_conv/T_patch arms (2026-11-28); 1 s
python scripts/add_std_patch_scores.py

# 1c. external StepMania model (Franks et al.; Meatball ONNX; needs onnxruntime)
python scripts/export_franks_meatball_scores.py --splits val,test
python scripts/add_franks_scores.py

# 2. mandatory validation, in-sample test beta, arms only; 29 s
python scripts/rank_metric_suite.py --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split test --test-split test \
  --scores results/unified/full_p4_s1/scores_arms_1m.parquet \
  --out results/unified/full_p4_s1/validate_insample_arms.json \
  --out-csv results/unified/full_p4_s1/validate_insample_arms.csv --calib-pairs 5000000

# 3. headline table, beta fitted on val, frozen for test; 58 s
python scripts/rank_metric_suite.py --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores.parquet \
  --out results/unified/full_p4_s1/metrics.json \
  --out-csv results/unified/full_p4_s1/metrics.csv --calib-pairs 5000000

# 4. common-chart sensitivity; 58 s
python scripts/rank_metric_suite.py --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores.parquet \
  --out results/unified/full_p4_s1/metrics_common.json \
  --out-csv results/unified/full_p4_s1/metrics_common.csv --calib-pairs 5000000 --common
```

Deliverables: `scores.parquet` (20,945 rows; 22 score columns, including the four `T_*` columns and `Franks`), `metrics.json` / `metrics.csv` (headline), `metrics_common.json` / `metrics_common.csv`, `validate_insample_arms.json` / `.csv`, `scores_meta.json` (coverage + content-head fit diagnostics), `scores_arms_1m.parquet` (validation subset). The four `T_*` columns come from `results/d2v_e1_e3/h4c/a20d/{1m,300k}/{T_conv,T_patch}/s1/` and are merged by `scripts/add_std_patch_scores.py`.


### Reproduce: DCR + external (post-hoc)

~~~bash
cp results/unified/full_p4_s1/scores.parquet results/unified/full_p4_s1/scores_ext.parquet
python scripts/add_external_arms.py --mode p4 \
  --base-scores results/unified/full_p4_s1/scores_ext.parquet \
  --split-table data/processed/step1_h4c_s1.parquet --calib-split val --fit-pairs 2000000
python scripts/rank_metric_suite.py --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores_ext.parquet \
  --out results/unified/full_p4_s1/metrics_ext.json \
  --out-csv results/unified/full_p4_s1/metrics_ext.csv --calib-pairs 5000000
~~~
