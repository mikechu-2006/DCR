# E3 / E4 results

## E4: 32 global tokens vs their mean (l512 ep08, frozen B base)

| arm | test record | d vs B | d vs mean |
|---|---|---|---|
| B (frozen readout reference) | 0.541518 | — | — |
| mean | 0.546065 | +0.00455 [+0.00375, +0.00531] | — |
| meang | 0.544695 | +0.00318 [+0.00228, +0.00402] | -0.00137 [-0.00190, -0.00084] |
| softmax | 0.545792 | +0.00427 [+0.00332, +0.00515] | -0.00027 [-0.00095, +0.00047] |
| transformer | 0.553005 | +0.01149 [+0.01025, +0.01264] | +0.00694 [+0.00585, +0.00806] |

Per-seed test records:
- mean: s0=0.547550, s1=0.549108, s2=0.548814
- meang: s0=0.543789, s1=0.548019, s2=0.550345
- softmax: s0=0.548708, s1=0.547942, s2=0.552956
- transformer: s0=0.557186, s1=0.563704, s2=0.557239

## E3: true block order on top of frozen B

| contrast | delta (record NLL) |
|---|---|
| order_ens_minus_inv_ens | +0.00048 [+0.00037, +0.00059] |
| order_ens_minus_B | -0.00101 [-0.00116, -0.00086] |

G3 verdict (order - inv): practical increment excluded within this block input / training budget (point +0.00048, CI [+0.00037, +0.00059]): no evidence that order helps, and any >=0.002 improvement is ruled out

Per-seed paired contrast (order_k - inv_k):
- s00: +0.00010 [+0.00001, +0.00020]
- s01: +0.00124 [+0.00094, +0.00155]
- s02: -0.00020 [-0.00033, -0.00005]

Subgroups (test, ensemble heads):
| subgroup | n pairs | order-inv | order-B |
|---|---|---|---|
| all | 838959 | +0.00048 [+0.00037, +0.00060] | -0.00101 [-0.00116, -0.00087] |
| S_internal4 | 449419 | +0.00055 [+0.00043, +0.00067] | -0.00129 [-0.00145, -0.00111] |
| S_both_300_500 | 17704 | +0.00154 [+0.00113, +0.00196] | +0.00083 [+0.00049, +0.00116] |
| S_le120 | 59830 | +0.00052 [+0.00023, +0.00082] | -0.00060 [-0.00091, -0.00030] |

Positive control (synthetic labels, lower NLL / higher acc is better):
| arm | best val NLL | final val acc |
|---|---|---|
| inv | 0.69315 | 0.4854 |
| order | 0.65760 | 0.6893 |

Shuffle diagnostics (mean over reps; record NLL delta vs unshuffled):
- inv/s00: shuffle -0.000000, group-swap -0.000000, invariance max|d|=3.73e-08
- inv/s01: shuffle +0.000000, group-swap +0.000000, invariance max|d|=1.19e-07
- inv/s02: shuffle -0.000000, group-swap -0.000000, invariance max|d|=3.73e-08
- order/s00: shuffle -0.000071, group-swap -0.000057, invariance max|d|=3.07e-02
- order/s01: shuffle -0.000013, group-swap +0.000004, invariance max|d|=3.20e-02
- order/s02: shuffle +0.000029, group-swap +0.000012, invariance max|d|=7.05e-02

---
Reminders: shuffle results are diagnostics, not a null distribution; E3 claims are
limited to the frozen-B / block-mean / 2-layer-transformer budget; E4 has 3 readout
seeds and one pretraining seed.
