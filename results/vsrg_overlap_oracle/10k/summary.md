# VSRG benchmark x DCR behaviour, rate-matched overlap

pairbest: `data/processed/step1_10k_pairbest.parquet`

Play table keeps **CL only** (DT/NC/HT rejected) => every play is rate 1.0, so only benchmark rows with `rate == 1.0` may be compared.

- played benchmark bids: 201
- rate == 1.0 rows on those bids: 38
### rate == 1.0 (n = 38)

- charts **38**, rows 31413, players 6370, segments 6473, pairs 119,983
- **oracle in-sample NLL 0.4536** (out-of-player 0.4569); split-half reliability 0.990; label sd 1.52

| vs | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| expected | **0.917** | [0.797, 0.969] | 0.866 |
| sunny_star | **0.919** | [0.809, 0.963] | 0.941 |
| msd_overall | **0.855** | [0.693, 0.931] | 0.871 |

| fixed signal vs expected | Spearman | 95% CI |
|---|---:|---|
| sunny_star | 0.949 | [0.879, 0.977] |
| msd_overall | 0.791 | [0.604, 0.890] |

### rate == 1.0 and osu md5 matches local cache (n = 37)

- charts **37**, rows 29981, players 6347, segments 6448, pairs 107,695
- **oracle in-sample NLL 0.4603** (out-of-player 0.4714); split-half reliability 0.994; label sd 1.53

| vs | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| expected | **0.922** | [0.807, 0.971] | 0.866 |
| sunny_star | **0.926** | [0.824, 0.966] | 0.943 |
| msd_overall | **0.859** | [0.703, 0.933] | 0.871 |

| fixed signal vs expected | Spearman | 95% CI |
|---|---:|---|
| sunny_star | 0.949 | [0.880, 0.977] |
| msd_overall | 0.795 | [0.606, 0.888] |
