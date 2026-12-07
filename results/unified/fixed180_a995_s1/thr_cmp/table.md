# Frozen a20d window head: Lp pooling vs threshold pooling (fixed180)

2026-12-03 · CPU only · no GPU · no finetune

## Data

Cached frozen-a20d window vectors: data/processed/h4c_a20d_window_vectors/{train,val,test}.parquet
(16 s windows, 512-d valid-frame mean h); judgement counts p_w from h4c_a20d_window_notes.parquet.
fixed180 subset: train 12,952 charts / 127,441 valid windows; val 1,449 / 14,318; test 1,357 / 15,668.

Two feature variants:
- raw h: u = h (no per-window L2)
- per-window L2: u = l2(h)  (the requested l2 position)

## Model

local score: s_{m,w} = w^T u_{m,w}

Lp: d^+_{m,w}=max(s_{m,w}+b,0); x_m = ( sum_w p_w (d^+)^p / sum_w p_w )^{1/p}; p=1,2,3,4,8

Threshold: x_m solves sum_w p_w (s_{m,w}-x_m)_+ = delta * P_m;
closed form x_m = max_k (S_k - delta P_m)/W_k over sorted s, W_k=sum_{j<=k} p_j, S_k=sum_{j<=k} p_j s_j.

Head w: BT NLL + L2 1e-3 on fixed180 train pairs, pair-uniform; ext5 stack fitted on val, test frozen; beta val.

## Main table (test record NLL)

| feature | aggregation | val D | test D | test ext5 | ext5-D |
|---|---|---:|---:|---:|---:|
| raw h | Lp p=1 | 0.586041 | 0.575232 | 0.547191 | -0.028041 |
| raw h | Lp p=2 | 0.583222 | 0.570799 | 0.545932 | -0.024867 |
| raw h | Lp p=3 | 0.581837 | 0.568635 | 0.545263 | -0.023372 |
| raw h | Lp p=4 | 0.581161 | 0.567450 | 0.544953 | -0.022497 |
| raw h | Lp p=8 | 0.580447 | 0.565999 | 0.544819 | -0.021180 |
| raw h | Thr delta=0.02 | 0.587322 | 0.582179 | 0.554122 | -0.028056 |
| raw h | Thr delta=0.035 | 0.585076 | 0.580256 | 0.553370 | -0.026885 |
| raw h | Thr delta=0.05 | 0.583651 | 0.576911 | 0.551906 | -0.025005 |
| raw h | Thr delta=0.10 | 0.581550 | 0.570960 | 0.548954 | -0.022006 |
| per-window L2 | Lp p=1 | 0.616333 | 0.605089 | 0.564287 | -0.040802 |
| per-window L2 | Lp p=2 | 0.613136 | 0.600713 | 0.563576 | -0.037138 |
| per-window L2 | Lp p=3 | 0.611102 | 0.598043 | 0.563128 | -0.034915 |
| per-window L2 | Lp p=4 | 0.609728 | 0.596416 | 0.562869 | -0.033547 |
| per-window L2 | Lp p=8 | 0.607454 | 0.594960 | 0.562946 | -0.032013 |
| per-window L2 | Thr delta=0.02 | 0.610997 | 0.601489 | 0.564441 | -0.037048 |
| per-window L2 | Thr delta=0.035 | 0.608037 | 0.598131 | 0.563624 | -0.034507 |
| per-window L2 | Thr delta=0.05 | 0.607237 | 0.596471 | 0.563103 | -0.033367 |
| per-window L2 | Thr delta=0.10 | 0.608062 | 0.594152 | 0.562220 | -0.031932 |
| baseline | old probe (post-pool L2, 24w) |  | 0.600689 | 0.562608 |  |
| baseline | frozen D 1M + ext5 |  | 0.561534 | 0.535823 |  |
| baseline | frozen D 300k + ext5 |  | 0.550737 | 0.531720 |  |

## Threshold delta sensitivity (raw h)

| delta | active mean | active frac | test D | test ext5 |
|---|---:|---:|---:|---:|
| 0.02 | 1.841 | 0.0767 | 0.582179 | 0.554122 |
| 0.035 | 2.346 | 0.0977 | 0.580256 | 0.553370 |
| 0.05 | 2.779 | 0.1158 | 0.576911 | 0.551906 |
| 0.10 | 3.879 | 0.1616 | 0.570960 | 0.548954 |

In the tested range larger delta (more active mass) is monotonically better, approaching the Lp p=1 mean;
at delta=0.10 threshold is still worse than Lp p=8.

## Paired CIs (account x mapset, 300-600 reps)

- raw p8 - raw p4: D -0.001451 [-0.00475,+0.00130]; ext5 -0.000134 [-0.00201,+0.00156] (not significant)
- raw p8 - raw p1: D -0.009232 [-0.02059,-0.00143] (significant); ext5 -0.002372 [-0.00864,+0.00238] (not)
- raw Thr d=0.10 - raw p8: D +0.004960 [-0.00103,+0.01212] (not); ext5 +0.004135 [+0.00035,+0.00875] (threshold significantly worse)
- raw Thr d=0.10 - raw p1: D -0.004272 [-0.02072,+0.00953]; ext5 +0.001763 [-0.00793,+0.00950] (threshold ~ mean)
- L2 Thr d=0.10 - L2 p8: D -0.000808 [-0.00338,+0.00134]; ext5 -0.000726 [-0.00208,+0.00047] (not significant)

## Conclusions

1. **Lp p=8 is the best frozen-pretrained-a20d method** in this comparison: D 0.565999, ext5 0.544819.
2. **Threshold pooling does not beat Lp.** Best threshold (raw, delta=0.10) is D 0.570960 / ext5 0.548954;
   it is significantly worse than Lp p=8 on ext5 (+0.00414, CI [+0.00035,+0.00875]).
3. **Per-window L2 hurts**: raw p8 D 0.565999 vs L2 p8 D 0.594960 (+0.02896); ext5 0.544819 vs 0.562946 (+0.01813).
   Moving L2 before the head discards window magnitude, which the raw-h head uses.
4. **p=8 val selection is reproduced**: raw Lp valD p8=0.580447 is the best of p1/2/3/4/8.
   Test gain p8-p4 is not significant (D -0.00145), consistent with saturation.
5. **Best overall ext5 remains frozen D_ext5 300k = 0.531720** (fine-tuned D family, not frozen pretrained a20d).

## Files

- summary_all_lp_thr.json (all numbers)
- p_lp/ (raw Lp p1-4), p_lp_p8/ (raw p8)
- p_lp_l2/ (L2 Lp p1-4), p_lp_l2_p8/ (L2 p8)
- thr_raw/, thr_l2/ (threshold delta sweeps + evals)
- fit_threshold_probe.py / fit_lp_probe.py