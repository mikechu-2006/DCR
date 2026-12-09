# 顺序 vs init 方差（L128 ep05）

| arm | SD8(test record) | 95% CI | score-space RMS | mean Spearman |
|---|---:|---|---:|---:|
| pool_mlp | 0.005765 | [0.005257, 0.006277] | 0.0901 | 0.9874 |
| mlp_pool | 0.001961 | [0.001767, 0.002193] | 0.0534 | 0.9958 |

DeltaSD(token-pool) = -0.003804 [-0.004358, -0.003209]

8-head equal ensemble: pool 0.552463, token 0.543893, delta -0.008570 [-0.009922, -0.007115]

