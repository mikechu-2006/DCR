# E3/E4 补充实验：交换 pooling 与 MLP 顺序（2026-12-07）

预注册：`results/e3_e4/pool_mlp_prereg.json`。冻结 L512 ep08 encoder，两臂共享线性底座 `w_A·ẑ`、同一 MLP 形状/canonical 初始化、同 pair 采样、3 个读出 seed、val-β→test、player_id_base 聚类配对 bootstrap 2000。

| 臂 | val record | test record（val-β，主口径） | test record（test-β oracle） |
|---|---:|---:|---:|
| pool_mlp（现行 B：pool→MLP） | 0.560846 | 0.541518 | 0.541378 |
| mlp_pool（交换：MLP→pool） | 0.555229 | 0.542231 | 0.540966 |

**主对照 mlp_pool − pool_mlp = +0.00071 [−0.00049, +0.00180]**（null，点估计略差）。

- 逐 seed：s0 −0.00295 [−0.00420, −0.00169]、s1 +0.00208 [+0.00064, +0.00346]、s2 −0.00032 [−0.00169, +0.00112] → 符号不稳定。
- pool_mlp 与矩阵 B 完全一致（0.5415181986 vs 0.5415181736；β 0.7924308 vs 0.7924313）。
- 诊断：mlp_pool val record 更好（0.5552 vs 0.5608，三 seed 一致）但 test 不改善；β_val 0.8365 vs β_test 0.7483（校准迁移更差）；oracle test-β 0.540966、共享 β 0.541290、test pair acc +0.00161。
- 判定：交换顺序没有协议层面的提升；token 级难度在 val 上更拟合但未迁移到 test。

产物：`results.json`、`bootstrap_primary.json`、`bootstrap_vs_B.json`、`bootstrap_seed{0,1,2}.json`、`replay_check.json`、`calibration_diagnostics.json`。
