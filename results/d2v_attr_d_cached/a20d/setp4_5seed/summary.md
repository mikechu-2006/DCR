# P2 / P4 multi-seed summary

Seeds are train/test split seeds; model seed is fixed at 0.

## P4（新玩家 + 新 chart，6×6 / 4×4）

ceiling NLL = 0.53234 ± 0.00776 （5 seeds）

| 方法 | test NLL | Pearson(d,b) | Spearman(d,b) |
|---|---|---|---|
| CM3P + external 线性 | 0.56443 ± 0.00561 | 0.7879 ± 0.0265 | 0.6485 ± 0.0209 |
| CM3P 线性 (λ1e-3) | 0.57651 ± 0.00580 | 0.7727 ± 0.0232 | 0.6150 ± 0.0225 |
| Sunny | 0.61060 ± 0.00500 | 0.6607 ± 0.0186 | 0.6039 ± 0.0090 |
| Daniel | 0.62457 ± 0.00740 | 0.6302 ± 0.0173 | 0.5560 ± 0.0114 |
| star | 0.64506 ± 0.00700 | 0.6110 ± 0.0215 | 0.5523 ± 0.0098 |

