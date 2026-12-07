# P2 / P4 multi-seed summary

Seeds are train/test split seeds; model seed is fixed at 0.

## P4（新玩家 + 新 chart，6×6 / 4×4）

ceiling NLL = 0.53234 ± 0.00776 （5 seeds）

| 方法 | test NLL | Pearson(d,b) | Spearman(d,b) |
|---|---|---|---|
| CM3P + external 线性 | 0.56797 ± 0.00843 | 0.7851 ± 0.0258 | 0.6512 ± 0.0213 |
| CM3P 线性 (λ1e-3) | 0.58060 ± 0.00764 | 0.7676 ± 0.0300 | 0.5990 ± 0.0409 |
| Sunny | 0.61060 ± 0.00500 | 0.6607 ± 0.0186 | 0.6039 ± 0.0090 |
| Daniel | 0.62457 ± 0.00740 | 0.6302 ± 0.0173 | 0.5560 ± 0.0114 |
| star | 0.64506 ± 0.00700 | 0.6110 ± 0.0215 | 0.5523 ± 0.0098 |

