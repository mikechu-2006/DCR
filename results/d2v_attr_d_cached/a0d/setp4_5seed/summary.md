# P2 / P4 multi-seed summary

Seeds are train/test split seeds; model seed is fixed at 0.

## P4（新玩家 + 新 chart，6×6 / 4×4）

ceiling NLL = 0.53232 ± 0.00776 （5 seeds）

| 方法 | test NLL | Pearson(d,b) | Spearman(d,b) |
|---|---|---|---|
| CM3P + external 线性 | 0.59169 ± 0.00811 | 0.7182 ± 0.0277 | 0.5601 ± 0.0287 |
| CM3P 线性 (λ1e-3) | 0.60011 ± 0.00742 | 0.6878 ± 0.0307 | 0.5015 ± 0.0382 |
| Sunny | 0.61060 ± 0.00500 | 0.6608 ± 0.0186 | 0.6040 ± 0.0090 |
| Daniel | 0.62457 ± 0.00740 | 0.6303 ± 0.0173 | 0.5561 ± 0.0114 |
| star | 0.64506 ± 0.00700 | 0.6110 ± 0.0215 | 0.5525 ± 0.0098 |

