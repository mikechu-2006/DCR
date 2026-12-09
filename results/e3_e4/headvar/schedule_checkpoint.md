# 4 读数：退火日程 × checkpoint 选择（L128 ep05）

| readout | SD8 | mean test | 8 头等权 test | best_ep |
|---|---:|---:|---:|---|
| sched_10ep/best | 0.002433 | 0.548554 | 0.544888 | [9, 9, 6, 2, 2, 3, 8, 9] |
| sched_10ep/final | 0.002255 | 0.549785 | 0.546722 | [9, 9, 6, 2, 2, 3, 8, 9] |
| sched_40ep/best | 0.004996 | 0.549951 | 0.545505 | [8, 9, 6, 2, 2, 3, 8, 6] |
| sched_40ep/final | 0.002081 | 0.551231 | 0.546593 | [8, 9, 6, 2, 2, 3, 8, 6] |

| contrast | point [95% CI] |
|---|---|
| sd_final_sched10_minus_sched40 | +0.000160 [-0.000076, +0.000395] |
| sd_best_sched10_minus_sched40 | -0.002558 [-0.002845, -0.002267] |
| sd_sched10_final_minus_best | -0.000186 [-0.000430, +0.000061] |
| sd_sched40_final_minus_best | -0.002903 [-0.003291, -0.002521] |
| ens_final_sched10_minus_sched40 | +0.000135 [-0.000094, +0.000367] |
| ens_best_sched10_minus_sched40 | -0.000615 [-0.000814, -0.000417] |
