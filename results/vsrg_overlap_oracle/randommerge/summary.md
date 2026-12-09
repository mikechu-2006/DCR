# VSRG benchmark x DCR behaviour, rate-matched overlap

pairbest: `data/processed/step1_randommerge_pairbest.parquet`

Play table keeps **CL only** (DT/NC/HT rejected) => every play is rate 1.0, so only benchmark rows with `rate == 1.0` may be compared.

- played benchmark bids: 202
- rate == 1.0 rows on those bids: 39
### rate == 1.0 (n = 39)

- charts **39**, rows 1915, players 512, segments 521, pairs 6,862
- **oracle in-sample NLL 0.4260** (out-of-player 0.4508); split-half reliability 0.924; label sd 1.50

| vs | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| expected | **0.928** | [0.841, 0.965] | 0.852 |
| sunny_star | **0.924** | [0.827, 0.961] | 0.932 |
| msd_overall | **0.830** | [0.661, 0.920] | 0.852 |

| fixed signal vs expected | Spearman | 95% CI |
|---|---:|---|
| sunny_star | 0.948 | [0.879, 0.977] |
| msd_overall | 0.754 | [0.559, 0.873] |

### rate == 1.0 and osu md5 matches local cache (n = 37)

- charts **37**, rows 1836, players 510, segments 519, pairs 6,173
- **oracle in-sample NLL 0.4266** (out-of-player 0.4749); split-half reliability 0.886; label sd 1.53

| vs | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| expected | **0.941** | [0.863, 0.973] | 0.850 |
| sunny_star | **0.940** | [0.868, 0.968] | 0.937 |
| msd_overall | **0.847** | [0.674, 0.933] | 0.859 |

| fixed signal vs expected | Spearman | 95% CI |
|---|---:|---|
| sunny_star | 0.949 | [0.880, 0.977] |
| msd_overall | 0.795 | [0.606, 0.888] |
