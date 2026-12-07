# fixed180_a995: frozen D300k + Lp p=8, and Lp 300k fine-tune

2026-12-04.  p=8 fixed by the earlier val selection.  Test is read once per
selected arm; ext5 is fitted on val and frozen for test.  Cross-arm CIs below
are player-cluster paired bootstrap (2000 reps); within-arm D_ext5-D CIs are
the account x mapset bootstrap from eval_d_ext5_fixed180.py.

## Test (record NLL)

| arm | encoder | readout / loss | D | ext5 | ext5 beta |
|---|---|---|---:|---:|---:|
| D300k native | D 300k | mean + ChartHead, BT | 0.550737 | 0.531720 | 1.0382 |
| A-BT | D 300k frozen | Lp p=8 linear, BT | 0.557501 | 0.538720 | 1.0187 |
| A-Gauss | D 300k frozen | Lp p=8 linear, Gaussian | 0.554131 | 0.535352 | 1.0202 |
| B1-BT 300k | a20d -> 300k | Lp p=8 linear, BT | 0.566772 | 0.543930 | 1.0212 |
| B1-Gauss 150k | a20d -> 150k | Lp p=8 linear, Gaussian | 0.549527 | 0.535988 | 1.0360 |
| B1-Gauss 300k | a20d -> 300k | Lp p=8 linear, Gaussian | 0.568747 | 0.540611 | 1.0234 |
| B2-BT 300k | D300k -> +300k | Lp p=8 linear, BT | 0.557282 | 0.536369 | 1.0312 |
| B2-Gauss 300k | D300k -> +300k | Lp p=8 linear, Gaussian | 0.556242 | 0.534766 | 1.0270 |
| B3 mean+Gauss 150k | D300k -> +150k | mean + ChartHead, Gaussian | 0.544278 | 0.532610 | 1.0283 |
| ChartHead-Lp p1 (β=1) | D300k frozen | per-window ChartHead, p=1 | 0.543591 | **0.525770** | 1.0000 |
| ChartHead-Lp p1 (own β) | D300k frozen | per-window ChartHead, p=1 | 0.541986 | 0.526133 | 1.0257 |
| ChartHead-Lp p2 | D300k frozen | per-window ChartHead, p=2 | 0.541870 | 0.527057 | 1.0232 |
| ChartHead-Lp p4 | D300k frozen | per-window ChartHead, p=4 | 0.545227 | 0.528895 | 1.0233 |

Cross-arm ext5 delta vs D300k native (positive = worse):

| arm | delta ext5 | 95% CI |
|---|---:|---|
| A-BT | +0.007000 | [+0.005869, +0.008119] |
| A-Gauss | +0.003632 | [+0.002619, +0.004646] |
| B1-BT 300k | +0.012210 | [+0.010937, +0.013480] |
| B1-Gauss 300k | +0.008891 | [+0.007762, +0.010111] |
| B1-Gauss 150k | +0.004268 | [+0.003169, +0.005372] |
| ChartHead-Lp p1 (β=1) | **−0.005950** | [−0.007258, −0.004594] |
| ChartHead-Lp p1 (own β) | −0.005587 | [−0.006950, −0.004181] |
| ChartHead-Lp p2 | −0.004663 | — |
| ChartHead-Lp p4 | −0.002825 | — |
| B3 mean+Gauss 150k | +0.000890 | [−0.000084, +0.001902] |
| B2-BT 300k | +0.004649 | [+0.003614, +0.005740] |
| B2-Gauss 300k | +0.003046 | [+0.001943, +0.004215] |

Pure D, B1-Gauss 150k vs D300k: 0.549527 vs 0.550737, delta -0.001210,
95% CI [-0.002573, +0.000214] (not significant).  Pairwise sign accuracy on
test: 0.72575 vs 0.72405.

## Val (record NLL; own-val beta)

| arm | D | ext5 |
|---|---:|---:|
| D300k native | 0.568679 | 0.560892 |
| A-BT | - | 0.560836 |
| A-Gauss | - | 0.557701 |
| B1-BT 300k | 0.571045 | 0.560731 |
| B1-Gauss 150k | 0.563751 | 0.559009 |
| B1-Gauss 300k | 0.578664 | 0.566099 |
| B2-BT 300k | 0.566971 | 0.557318 |
| B2-Gauss 300k | 0.563274 | 0.554861 |
| B3 mean+Gauss 150k | 0.565485 | 0.559818 |
| ChartHead-Lp p1 | — | 0.545711 |
| ChartHead-Lp p2 | — | 0.548376 |
| ChartHead-Lp p4 | — | 0.551212 |
| B1-Gauss 50k | — | 0.563560 |
| B1-Gauss 100k | — | 0.565567 |

B1-Gauss val curve (record, own-val beta): 50k 0.582499, 100k 0.575579,
150k 0.563751, 200k 0.573362, 250k 0.565462, 300k 0.578664.  Best at 150k,
then overfits.  B1-BT is still improving at 300k: 50k 0.597747 ->
300k 0.571045.

## Findings

1. A refit per-window ChartHead with p=1 beats D300k native.  With beta=1 it
   gets ext5 0.525770 vs 0.531720, delta -0.005950, 95% CI [-0.007258,
   -0.004594]; pure D 0.543591.  With own val beta it is 0.526133 (+0.000363
   worse than beta=1).  Beta is not needed for this trained model; removing it
   does not hurt.  p=2 (0.527057) and p=4 (0.528895) are also better than
   native but worse than p=1, so p=1 is the best aggregate for this head.
   B3 mean+Gauss is next: 0.532610 (+0.000890, CI crosses zero).
2. The frozen D300k ChartHead applied per window is bad: p=1/2/4 test pure D
   0.578318/0.573783/0.575645, sign 0.678/0.677/0.671.  Refitting the
   per-window ChartHead is essential; after refit p=1 is the new best.  The
   p=1 refit is head-then-mean+clamp, not the native pool-then-head baseline.
3. Within the Lp family, Gaussian is consistently better than BT at fixed architecture: A 0.538720
   -> 0.535352; B1 300k 0.543930 -> 0.540611; B2 300k 0.536369 -> 0.534766.
   The direction is real, but the gain is not enough to beat D300k ext5.
4. The clean B3 test (D300k mean+ChartHead, only BT -> Gaussian, 150k) shows
   the loss effect clearly: pure D 0.550737 -> 0.544278, delta -0.006459,
   95% CI [-0.007745, -0.005115].  But ext5 only improves 0.01902 -> 0.01167,
   so D_ext5 0.531720 -> 0.532610, delta +0.000890, CI crosses zero.  Gaussian
   improves the native encoder; ext5 stacking erases the gain.
   In contrast, B2 (start from D300k and continue with Lp) degrades pure D:
   0.550737 -> 0.556242, sign 0.7241 -> 0.7192.  Lp fine-tuning hurts cold-test
   ranking even though val improves.
5. Dense checkpoints show Gaussian overfitting after 150k.  B1-BT does not
   overfit by 300k (val still decreasing).
6. Gaussian scale drifts: B1-Gauss 300k val beta 19.75 vs beta_train 7.96;
   beta=1 test NLL 0.676782 vs own-beta 0.568747.  Gains depend on val beta
   refit, as in docs/gaussian_logloss.md.

## Artifacts

- A: `runs/d2v_e1_e3/h4c/fixed180_a995/d300k_lp/{p1_bt,p8_bt,p8_gauss}` on bld;
  ext5 tables in `results/unified/fixed180_a995_s1/d300k_lp/p8_*_ext5`.
- B1: `runs/d2v_e1_e3/h4c/fixed180_a995/train/B1_{bt,gauss}/s1` on HPC;
  val curves in `results/unified/fixed180_a995_s1/d300k_lp/B1_*_valcurve.csv`.
- B2: `runs/d2v_e1_e3/h4c/fixed180_a995/train/B2_{bt,gauss}/s1` on HPC;
  ext5 tables in `results/unified/fixed180_a995_s1/d300k_lp/B2_*_300k_ext5`.
- B3: `runs/d2v_e1_e3/h4c/fixed180_a995/train/B3_mean_gauss/s1` on HPC.
- ChartHead-Lp refit: `results/unified/fixed180_a995_s1/d300k_lp/charthead_lp_refit/`
  on bld; p2/p4 in `charthead_lp_refit_p24c/`; ext5 tables in
  `charthead_lp_refit_p{1,2,4}_ext5`.
- B3: `runs/d2v_e1_e3/h4c/fixed180_a995/train/B3_mean_gauss/s1` on HPC;
  ext5 table in `results/unified/fixed180_a995_s1/d300k_lp/B3_mean_gauss_150k_ext5`.
## p sweep and B1-Gauss checkpoints

D300k (p8-fitted Lp head, p changed only at inference): val record is best at
p=4 (BT head 0.569339; Gauss head 0.565697 vs p8 0.572436 / 0.567704).  At
p=4 the Gauss-head model gets test pure D 0.548264 (vs D300k 0.550737, delta
-0.002473, CI [-0.003691, -0.001195]) and test ext5 0.532356 (vs 0.531720,
delta +0.000636, CI [-0.000385, +0.001619], not significant).  Refitting the
head at p=4 gives ext5 0.532917, so the p4 inference variant is the best A-arm.

B1-Gauss 150k per-window p sweep: val record is best at p=6 (0.563363; p=4
0.563707; p=8 0.563753; p=20 0.570314).  Test at the val-selected p=6: pure D
0.549058, ext5 0.535493 -- better than p=8 (0.549527 / 0.535988) but still
behind D300k.

B1-Gauss checkpoint sweep (p=8 for 50k/100k/300k, p=6 for 150k): test ext5
50k 0.535380, 100k 0.542111, 150k 0.535493, 300k 0.540611.  Test prefers 50k;
val prefers 150k.  300k is clearly overfit on test.
## Gaussian ChartHead-Lp with val-fitted beta

| arm | D | ext5 | ext5 beta |
|---|---:|---:|---:|
| ChartHead-Lp BT p1 | 0.541986 | **0.526133** | 1.0257 |
| ChartHead-Lp Gauss p1 | 0.542621 | 0.526802 | 1.0236 |
| ChartHead-Lp Gauss p2 | 0.575461 | 0.532313 | 1.0320 |
| ChartHead-Lp Gauss p4 | 0.577718 | 0.534193 | 1.0293 |

Fitting beta again recovers most of the Gaussian pure-D loss vs beta=1, but
Gaussian p1 is still 0.000669 worse than BT p1 on ext5 and 0.000635 worse on
pure D.  p2/p4 are far behind.  The Gaussian target does not improve this
per-window ChartHead; BT+ChartHead+Lp p=1 remains best.

## Beta=1 protocol (train/val/test all beta=1)

No beta fitting anywhere.  NLL uses **raw d** directly as the logit; the ext5
stack uses raw D plus z-scored ext features.

| arm | D | ext5 |
|---|---:|---:|
| D300k native | 0.550498 | 0.532583 |
| ChartHead-Lp BT p1 | 0.548228 | **0.526246** |
| ChartHead-Lp Gauss p1 | 0.576362 | 0.526357 |
| ChartHead-Lp Gauss p2 | 0.574435 | 0.531700 |
| ChartHead-Lp Gauss p4 | 0.582484 | 0.533732 |

Gaussian p1 is the best Gaussian arm, but it is only **0.000111** worse than
BT p1 on ext5 and much worse on pure D.  p4 has the best Gaussian val pure-D
record (0.581308) but the worst Gaussian ext5, another val/test reversal.  With
beta=1 the Gaussian gain seen under val-fitted beta disappears; beta was doing
real calibration work.  BT p1 remains the best beta=1 arm.

## External-signal ablation on ChartHead-Lp BT p1

Val-fitted beta, record NLL.  D-only = 0.541986.

| features (plus D) | test ext5 | gain vs D |
|---|---:|---:|
| none (D only) | 0.541986 | — |
| log_len + od | 0.539325 | 0.002661 |
| log_n + log_len + od | 0.539350 | 0.002636 |
| msd + sunny | 0.530761 | 0.011225 |
| msd + sunny + log_len + od | 0.529993 | 0.011993 |
| msd + sunny + log_n + od | 0.529975 | 0.012011 |
| **full ext5** | **0.526133** | **0.015853** |

Removing MSD and sunny leaves only log_len + od, which recovers 0.00266 of the
0.01585 full ext5 gain (about 17%).  MSD + sunny carry most of the external
signal; log_n adds almost nothing once log_len + od are present.

## ChartHead refits at a shared learning rate

All four powers started from the same native D300k ChartHead and used the
same frozen window cache, 9,147,289 training pairs, seed 0, and BT objective.
Adam used a learning rate of `1e-3` and weight decay of `1e-4` for every
power. The power mean used per-chart numerical rescaling that was reversed
after pooling. Every run had a 300-step budget and 80-step patience, with
checkpoint selection by calibrated val record NLL. The final beta and ext5
stack were fitted on val and frozen for the 838,959 test pairs.

| p | Selected step | Val D | Test D | Test D + ext5 |
|---:|---:|---:|---:|---:|
| 1 | 280 | 0.552241 | 0.542886 | 0.526467 |
| **2** | 280 | **0.549421** | **0.538230** | **0.524076** |
| 4 | 150 | 0.552608 | 0.540031 | 0.525759 |
| 8 | 170 | 0.556658 | 0.545330 | 0.529629 |

p=2 also led val ext5 at 0.541657. On test, p=2 minus p=1 was
`-0.004656 [-0.009564, +0.000201]` on D and
`-0.002391 [-0.006017, +0.001170]` on D + ext5. The intervals use
600 paired account-by-mapset bootstrap draws. p=2 is the val-selected
candidate for this seed and split.

[Metrics and intervals](uniform_lr/metrics.json) ·
[Slurm launcher](uniform_lr/train.sbatch) ·
[Evaluation script](uniform_lr/evaluate.py) ·
[Checkpoints and training curves](uniform_lr/runs/) ·
[Method and reproduction guide](../../../../docs/fixed180_sota_reproduction.md)
