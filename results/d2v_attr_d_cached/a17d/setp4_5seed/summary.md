# P2 / P4 multi-seed summary

Seeds are train/test split seeds; model seed is fixed at 0.

## P4（新玩家 + 新 chart，6×6 / 4×4）

ceiling NLL = 0.53232 ± 0.00776 （5 seeds）

| 方法 | test NLL | Pearson(d,b) | Spearman(d,b) |
|---|---|---|---|
| CM3P + external 线性 | 0.58715 ± 0.00744 | 0.7215 ± 0.0287 | 0.5535 ± 0.0320 |
| CM3P 线性 (λ1e-3) | 0.59960 ± 0.00809 | 0.6742 ± 0.0369 | 0.4619 ± 0.0516 |
| Sunny | 0.61060 ± 0.00500 | 0.6608 ± 0.0186 | 0.6040 ± 0.0090 |
| Daniel | 0.62457 ± 0.00740 | 0.6303 ± 0.0173 | 0.5561 ± 0.0114 |
| star | 0.64506 ± 0.00700 | 0.6110 ± 0.0215 | 0.5525 ± 0.0098 |

