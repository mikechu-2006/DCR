# fixed180 SOTA 迁移到 VSRG Dan benchmark（5 折线性 β）

2026-12-07 · 脚本 [scripts/benchmark_sota_linear_eval.py](../scripts/benchmark_sota_linear_eval.py) ·
产物 [results/benchmark/eval_sota_linear/](../results/benchmark/eval_sota_linear/) ·
计划 [docs/plans/2026-12-07_vsrg_sota_linear_beta_plan.md](plans/2026-12-07_vsrg_sota_linear_beta_plan.md)

## 0. 一句话

把 [fixed180 SOTA](fixed180_sota_reproduction.md)（D300k 冻结编码器 + 逐窗 ChartHead +
判定数加权 p=2 幂平均 + ext5）原样搬到 benchmark 上，**没有迁移**：
纯 D 的 raw Spearman 只有 **0.800**、ext5 **0.830**，低于旧的 CM3P 头
（F180_L 0.877、RM_L 0.867）和 sunny_star（0.908）。
换成 5 折线性 β（不用 isotonic）后，MAE 0.874–0.964，也差于 F180_L 的 0.794。

## 1. 口径

| 项 | 内容 |
|---|---|
| 样本 | benchmark 1,382 行（1,246 RC / 102 LN / 34 course） |
| 折 | 5 折 chart-group LOCV（family × expected 五分位分层，groups = chart_group，seed 0），与旧 isotonic 同折 |
| 校准 | 每折 OLS expected ~ a + beta*score，4 折拟合、留出折预测；**所有方法同一口径**，含 published |
| 未校准 | 另报 raw Spearman/Kendall（秩不变，跨方法可比） |
| CI | chart_group bootstrap 1,000 |
| 迁移 | 1,382 图用 views_300000.pt 抽 16 s 窗（最多 24 窗，共 15,160 窗）→ head_p2.pt 逐窗打分 → p=2 幂平均 → 与 fixed180 val 上冻结的 ext5 系数组合 |

## 2. 主表（线性 β，out-of-fold）

| method | cov | MAE | RMSE | R2 | rho(cal) | rho(raw) |
|---|---:|---:|---:|---:|---:|---:|
| **D300K_P2（SOTA 纯 D）** | 100% | 0.9637 | 1.2924 | 0.801 | 0.8001 | 0.8001 |
| **D300K_EXT5（SOTA + ext5）** | 100% | 0.8736 | 1.1788 | 0.835 | 0.8297 | 0.8296 |
| F180_L（fixed180 CM3P linear） | 100% | **0.7940** | 1.0499 | 0.869 | **0.8766** | 0.8766 |
| RM_L（randommerge CM3P linear_extra） | 100% | 0.8095 | 1.0727 | 0.863 | 0.8670 | 0.8669 |
| D2V_A20D_P（产品 a20d 头） | 100% | 0.8088 | 1.0822 | 0.861 | 0.8638 | 0.8638 |
| sunny_star | 100% | 0.6560 | 0.8715 | 0.910 | 0.9080 | 0.9080 |
| msd_overall | 100% | 0.9143 | 1.2349 | 0.819 | 0.7923 | 0.7923 |
| Sunny（published，线性重校准） | 98.6% | 0.3884 | 0.5467 | 0.958 | 0.9049 | 0.9057 |
| Koishi | 80.0% | **0.1536** | 0.2030 | 0.952 | 0.8954 | 0.8954 |
| XDC1 | 87.4% | 0.2105 | 0.3253 | 0.921 | 0.8946 | 0.8948 |
| Mixed | 100% | 0.2895 | 0.5047 | 0.970 | **0.9201** | 0.9202 |
| Azusa | 92.5% | 0.2616 | 0.3861 | 0.978 | 0.9114 | 0.9114 |
| ISOR | 92.6% | 0.2669 | 0.3841 | 0.978 | 0.8971 | 0.8972 |
| Roxy | 81.8% | 0.2113 | 0.3072 | 0.910 | 0.8697 | 0.8697 |
| Daniel | 83.3% | 0.2465 | 0.3531 | 0.900 | 0.8661 | 0.8662 |
| Companella | 100% | 0.4708 | 0.6957 | 0.942 | 0.8845 | 0.8847 |
| P1h | 100% | 0.5180 | 0.6628 | 0.948 | 0.8470 | 0.8472 |

## 3. 为什么没迁移

1. **域差是量级上的**：benchmark 上 D 的分布 mean **8.38** sd 2.72，
   fixed180 val 是 mean **1.63** sd 1.66 —— 约 4 个标准差。
   线性校准能修仿射尺度，修不了排序；raw Spearman 0.800 说明排序本身变差。
2. **ext5 的增益来自外挂信号，不是 D**：0.800 → 0.830，而 sunny_star 单独 0.908。
3. **同 cohort 的 CM3P 头反而更稳**：F180_L（同一 fixed180 数据、CM3P legacy 内容）0.877，
   高于 D300k 的 0.800。fixed180 上"最强"的 D 读出，不等于最好的 Dan 估计器。
4. **榜单 SOTA 依然领先一个量级**：Koishi 0.154、XDC1 0.211、Azusa 0.262、Mixed 0.290；
   这些算法原生就是 Dan 尺度，线性重校准几乎不改变它们（rho(cal) ≈ rho(raw)）。

## 4. 限制

- 单 seed、单 checkpoint（views_300000.pt，sha256 51309ee1… 已核对）；未做多 seed 与 p∈{1,4,8} 敏感性。
- ext5 用 fixed180 val 上冻结的系数（不在 benchmark 上重拟合），避免标签泄漏，但外推 4σ 本身不利。
- benchmark 的 201 个训练重叠 bid 未单独剔除；旧文档显示影响在噪声量级。
- 没有跑 isotonic 对照；旧 isotonic 数字（RM-L 0.4216、Sunny 0.3367）与本表不可并列。

## 5. 复现

1. 抽取 1,382 图窗口向量（HPC GPU 约 5 min，本地 CPU 约 2 h）：

   python scripts/embed_pretrained_windows.py --ckpt runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt --split-table data/processed/benchmark_d2v_split.parquet --osu-dir data/benchmark_d2v_osu --out-dir results/benchmark/d300k_win --splits bench --device cuda --batch-charts 4

2. 逐窗打分 + ext5 + 5 折线性 β：

   python scripts/benchmark_sota_linear_eval.py --no-windows --out-dir results/benchmark/eval_sota_linear --bootstrap 1000

产物：results/benchmark/pred/D300K_P2.parquet、results/benchmark/eval_sota_linear/{summary.md,summary.csv,oof.parquet}、results/benchmark/d300k_win/win_bench.npz。

## 6. 重拟合读出头（②）与线性栈（④）：3-train / 1-val / 1-test

1,382 行太少，5 折 OOF 上直接训练 13 万参数的 ChartHead 容易过拟合，且没有干净的早停。
改用 **3 折训练 / 1 折验证 / 1 折测试**，轮换 5 次（每张图恰好当一次 test，val 取下一折）：
head 在 3 折上用 Dan 成对序做 BT 训练，**val 上早停**（每 10 步评估一次，patience 40），
④（线性 β 或 6 特征栈）**只在 val 上拟合**，test 全程不参与任何拟合。

| 方法 | ② head | ④ 校准 | MAE | R2 | rho |
|---|---|---|---|---:|---:|
| R0 | 冻结 fixed180 head | 线性 β | 0.9682 [0.924, 1.015] | 0.798 | 0.7989 |
| **R2** | **每折重拟合** | 线性 β | 0.9290 [0.885, 0.975] | 0.806 | 0.8580 |
| **R3** | 每折重拟合 | **6 特征线性栈** | **0.6377** [0.612, 0.670] | 0.915 | 0.8988 |
| SH | 打乱 Dan 训练（对照） | 线性 β | 1.5585 | 0.276 | 0.5474 |

同一 3/1/1 轮换下的对照（只拟合 ④）：

| 方法 | MAE | rho |
|---|---:|---:|
| Koishi | 0.1542 | 0.8952 |
| XDC1 | 0.2109 | 0.8945 |
| Roxy | 0.2116 | 0.8694 |
| Daniel | 0.2476 | 0.8657 |
| Azusa | 0.2620 | 0.9111 |
| ISOR | 0.2683 | 0.8971 |
| Mixed | 0.2899 | **0.9198** |
| Sunny（published） | 0.3890 | 0.9043 |
| Companella | 0.4729 | 0.8833 |
| P1h | 0.5203 | 0.8465 |
| sunny_star | 0.6566 | 0.9078 |
| F180_L | 0.7917 | 0.8758 |
| D2V_A20D_P | 0.8086 | 0.8632 |
| RM_L | 0.8088 | 0.8658 |
| msd_overall | 0.9154 | 0.7909 |

**读法**

1. **头是问题的一部分**：只重拟合 ②，rho 0.799 → 0.858（+0.06）、MAE 0.968 → 0.929。
   fixed180 的读出头确实和 benchmark 的 Dan 尺度/分布不匹配。
2. **④ 的增益主要来自外挂信号**：R3 的 rho 只再涨 0.04（0.858 → 0.899），
   MAE 大降（0.929 → 0.638）主要靠 msd/sunny/log_n/od/log_len。
3. **和自家方法比**：R2/R3 都优于同 cohort 的 F180_L（0.792 / 0.876）与 RM_L（0.809 / 0.866）；
   R3 的 MAE 略好于 sunny_star（0.638 vs 0.657），rho 略低（0.899 vs 0.908）。
4. **和榜单比**：R3 仍明显落后 Koishi（0.154）、XDC1（0.212）、Mixed（0.290）；
   在“同 3/1/1、同线性校准”的口径下，这个差距不是校准造成的。
5. **对照的解释**：SH 的 rho 0.547 不是随机水平，因为 head 从已训练的 head_p2.pt 初始化，
   打乱标签训练几步后仍保留部分原信号；因此它是“打乱标签后剩下多少”而不是纯 null。

**限制**：3 折训练只有约 830 张图；13 万参数的 head 靠早停与 weight decay 约束，
单次轮换的 test 只有约 276 张，轮换间差异明显（test MAE 0.87–0.99），
所以结论应看轮换汇总与 CI，不要看单折。
