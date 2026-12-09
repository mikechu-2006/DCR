# VSRG benchmark x DCR behaviour, rate-matched overlap

pairbest: `data/processed/step1_full_pairbest.parquet`

Play table keeps **CL only** (DT/NC/HT rejected) => every play is rate 1.0, so only benchmark rows with `rate == 1.0` may be compared.

- played benchmark bids: 202
- rate == 1.0 rows on those bids: 39
### rate == 1.0 (n = 39)

- charts **39**, rows 31864, players 6593, segments 6701, pairs 120,624
- **oracle in-sample NLL 0.4536** (out-of-player 0.4609); split-half reliability 0.997; label sd 1.50

| vs | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| expected | **0.909** | [0.789, 0.964] | 0.859 |
| sunny_star | **0.904** | [0.779, 0.958] | 0.934 |
| msd_overall | **0.846** | [0.694, 0.923] | 0.866 |

| fixed signal vs expected | Spearman | 95% CI |
|---|---:|---|
| sunny_star | 0.948 | [0.879, 0.978] |
| msd_overall | 0.754 | [0.556, 0.872] |

### rate == 1.0 and osu md5 matches local cache (n = 37)

- charts **37**, rows 30427, players 6569, segments 6675, pairs 108,292
- **oracle in-sample NLL 0.4603** (out-of-player 0.4570); split-half reliability 0.995; label sd 1.53

| vs | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| expected | **0.922** | [0.810, 0.971] | 0.866 |
| sunny_star | **0.926** | [0.826, 0.967] | 0.943 |
| msd_overall | **0.859** | [0.702, 0.933] | 0.871 |

| fixed signal vs expected | Spearman | 95% CI |
|---|---:|---|
| sunny_star | 0.949 | [0.879, 0.978] |
| msd_overall | 0.795 | [0.608, 0.889] |
