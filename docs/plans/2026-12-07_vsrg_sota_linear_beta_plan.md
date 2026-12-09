# 计划：fixed180 SOTA 上 VSRG Dan benchmark（5 折 + 线性 β）

2026-12-07 · 状态：**已完成** —— 结果见 [docs/benchmark_sota_2026-12.md](../benchmark_sota_2026-12.md)

## 0. 目标

把 [docs/fixed180_sota_reproduction.md](../fixed180_sota_reproduction.md) 里的 SOTA
（D300k 冻结编码器 → 逐窗 ChartHead → 按判定数 p=2 幂平均 → ext5）搬到 VSRG Dan benchmark 上，
并且把校准从 isotonic 换成 **5 折 + 线性 β**。

## 1. 被迁移的方法（fixed180 SOTA，2026-12-04）

| 项 | 值 |
|---|---|
| 编码器 | `runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt`（step 7,198） |
| 窗口 | 16 s 不重叠，最多 24 窗，窗内有效帧均值 → L2 归一化 |
| ChartHead | LayerNorm + 512→256 + GELU + 256→1，逐窗 `max(0, s_w)` |
| 聚合 | `D = (Σ n_w s_w^p / Σ n_w)^{1/p}`，p = 2，n_w = 窗内 note onset 数 |
| 头权重 | `results/unified/fixed180_a995_s1/d300k_lp/uniform_lr/runs/p2/head_p2.pt` |
| ext5 | 在 fixed180 val 上拟合的线性栈 + z-score 统计量（已归档常数，见 SOTA 文档 §ext5） |
| 原 cohort 成绩 | test record NLL：纯 D 0.538230、D+ext5 **0.524076** |

## 2. 校准（本轮主口径）

- **5 折 chart-group LOCV**：沿用 `benchmark_calibrate_eval.make_folds`
  （family × expected 五分位分层，StratifiedGroupKFold，groups = chart_group，seed 0），
  与旧 isotonic 结果同折。
- **线性 + β**：每折在 4 折上 OLS 拟合 `expected ~ a + β·score`，对留出折出 `got`；
  每折记录 β；不使用 isotonic。
- **线性校准对全部方法都做**（含 Sunny、Kochi/XDC1 等 published）：这样 MAE 才在同一校准族内可比。
- 另外报 **raw（未校准）Spearman**：单调校准不改变秩，所以这是跨方法的公平比较量。
- MAE 95% CI：chart_group bootstrap 1,000。

## 3. 臂

D300K_P2（纯 D）、D300K_EXT5（D+ext5）、RM_L、F180_L、D2V_A20D_P、
sunny_star、msd_overall、以及 benchmark 站点上的 10 个 published 算法
（Sunny/Daniel/XDC1/Koishi/Azusa/ISOR/Roxy/Companella/Mixed/P1h）。

## 4. 已就绪的部分（非窗口臂的预演，bootstrap 200）

线性 β 口径下（coverage 100% 的行）：

| method | MAE | rho(raw) |
|---|---:|---:|
| F180_L | 0.7940 | 0.8766 |
| RM_L | 0.8095 | 0.8670 |
| D2V_A20D_P | 0.8088 | 0.8638 |
| sunny_star | 0.6560 | 0.9080 |
| msd_overall | 0.9143 | 0.7923 |
| Koishi（80% 覆盖） | 0.1536 | 0.8954 |
| Mixed（100%） | 0.2895 | 0.9201 |

## 5. 产物

```
results/benchmark/d300k_win/win_bench_shard{0,1}.npz   # 1,382 图窗口向量
results/benchmark/pred/D300K_P2.parquet
results/benchmark/eval_sota_linear/{summary.md,summary.csv,oof.parquet}
```

## 6. 待办

- [x] 脚本：`scripts/benchmark_sota_linear_eval.py`（窗口打分 + ext5 + 线性 β 评测）
- [ ] 1,382 图窗口提取（2 个 shard，CPU，预计 ~2 h）
- [ ] 出表、写结果文档

## 7. 仍待确认

1. 是否需要把 **isotonic** 结果保留为对照列（当前脚本只算线性 β，isotonic 数字沿用旧表）。
2. 是否要在 `expected ≥ 12` 子集内重拟合线性 β（旧文档有此二级口径）。
3. 是否需要产出 benchmark 官方 `results/DCR-*.csv` 候选文件。
