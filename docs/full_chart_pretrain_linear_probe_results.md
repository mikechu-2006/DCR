# 整谱预训练 + 线性读出：结果（v1，mean 行已被 v2 取代）

> **2026-12-04 22:30 更新**：本页 §4/§6 的 mean 行受 judgement_mass 坐标 bug 影响，**已作废**。修正后的主表、global 对照和 S512-L 正结果见 [full_chart_pretrain_linear_probe_results_v2.md](full_chart_pretrain_linear_probe_results_v2.md)。本页保留作历史记录。

2026-12-04 · 5 臂 pretrain + 线性 probe + clean H4c baseline 已完成

计划：[2026-12-04_full_chart_pretrain_linear_probe.md](plans/2026-12-04_full_chart_pretrain_linear_probe.md)
状态：[full_chart_pretrain_linear_probe_status.md](full_chart_pretrain_linear_probe_status.md)

## 0. 一句话

在 fixed180 train 的 90.05 M token 上从头预训练 5–10 epoch，再用冻结 embedding 拟合线性 BT 头：

- D256 dense full attention 的 test record 为 **0.6187**；
- S256-G 的 common mean 读出为 **0.6148**，native global 读出为 **0.5896**；
- S512-L 的 native global 读出为 **0.5917**；
- 干净的 H4c a20d 16 s window24 baseline 为 **0.5812**。

结论：**full-chart 从头预训练仍然没有超过干净的 window24 baseline，但最好的 S256-G global 只差 0.0084，不是之前 leaky product baseline 下的 0.019。** 同宽度下 sparse G 略好于 dense full attention；global 反馈有稳定增益；D256 dense 明显更差。

## 1. 基线口径修正（关键）

之前主表用的 chart_content_d2v_a20d_prod 是 a20d **SSL 预训练**（不是行为 fine-tune），但它预训练时见过全部 21,949 张图，**包含 fixed180 val/test**，是 transductive/leaky baseline，不能当干净对照。product baseline 的 0.5707 偏乐观。

本报告改用 **H4c a20d**：

- checkpoint：runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt；
- 预训练清单：data2vec_main/splits/h4c/pretrain_ids.txt，mapset-clean，已移除 holdout song set；
- encoder **冻结**，24×16 s 窗；只拟合线性头，**没有行为 fine-tune**；
- embedding：data/processed/chart_content_d2v_a20d_full_window24.parquet（B1r），与 full_chart_probe.md 的 Linear 臂同源；
- **修正**：该 parquet 的实际池化是 **valid-token mean**，不是 judgement-weighted；按 valid token 数加权可逐位复现（test 1,362 张 cos=1.000000）。旧文档把这行写成 judgement-weighted 是错的。

### 1b. a20d baseline 双池化重测

用同一 checkpoint、同一批 24 窗向量，只改 chart 级池化：

| 池化 | 头 | full-val β | clean-val β | test record (full-val) | test record (clean-val) |
|---|---|---|---:|---:|---:|
| valid-token mean | BT | 0.984106 | 0.954125 | **0.576543** | **0.575863** |
| valid-token mean | Gaussian | 1.411595 | 1.371446 | **0.580008** | **0.579681** |
| judgement-weighted | BT | 0.908600 | 0.954125 | 0.584093 | 0.584054 |
| judgement-weighted | Gaussian | 1.354238 | 1.357446 | 0.586030 | 0.586055 |

**结论：a20d 的 judgement-weighted 池化反而更差约 0.006–0.007；clean baseline 应继续用 valid-token mean。** 这也说明 full-chart 的 judgement-weighted mean 读出不能直接和 0.5812 比，必须和同池化的 0.5862 比，或和 valid-mean 的 0.5812 比时改用 valid-mean 读出。

## 2. 设置

- 数据：fixed180_a995 train 13,035 张唯一谱，缺 81 张 .osu，实际 12,964 张；train 95.09 M token；pretrain-fit 90.05 M / 12,409 段，pretrain-val 5.03 M / 672 段。
- 预训练：data2vec masked span，mask_prob 0.065，mask_length 10；最多 10 epoch；早停。
- 线性头：冻结 backbone；按判定数 p_i 加权 chart 向量；Gaussian logloss 训练；测试仍为 fixed180 BT rank NLL；BT 头作对照。
- 读出：mean = chart token 的 p_i 加权均值；global = 32 个 global token 的均值（仅 S 臂）。
- 比较：2,000 次 player_id_base paired bootstrap。

## 3. 训练到的 epoch

| 臂 | 实际 epoch | best epoch | 说明 |
|---|---:|---:|---|
| D256 | 10 | 8 | 跑满 |
| S256-G | 5 | 2 | val 平台后早停 |
| S256-L | 4 | 1 | val 平台后早停 |
| S512-G | 3 | 0 | val 早期最好后变差 |
| S512-L | 5 | 2 | val 平台后早停 |

S 臂只训练 3–5 epoch，是重要限制。

## 4. 主表（Gaussian 头，clean baseline）

| 臂 | 读出 | test record | test pair | test macro | Δ record vs clean baseline |
|---|---|---:|---:|---:|---:|
| H4c a20d window24 | mean | **0.581221** | 0.582057 | 0.586207 | — |
| D256 ep8 | mean | 0.618654 | 0.616960 | 0.621450 | +0.037433 [0.035072, 0.039818] |
| S256-G ep2 | mean | 0.614809 | 0.614879 | 0.616099 | +0.033588 [0.031413, 0.035860] |
| S256-G ep2 | global | **0.589626** | 0.591121 | 0.592364 | **+0.008406 [0.006720, 0.010038]** |
| S256-L ep1 | mean | 0.617643 | 0.618253 | 0.618840 | +0.036422 [0.034061, 0.038902] |
| S256-L ep1 | global | 0.603873 | 0.605536 | 0.606328 | +0.022652 [0.020593, 0.024631] |
| S512-G ep0 | mean | 0.619395 | 0.621829 | 0.619146 | +0.038174 [0.035640, 0.040779] |
| S512-G ep0 | global | 0.599195 | 0.600172 | 0.601909 | +0.017974 [0.016022, 0.019846] |
| S512-L ep2 | mean | 0.613762 | 0.614130 | 0.615419 | +0.032541 [0.030359, 0.034854] |
| S512-L ep2 | global | 0.591655 | 0.591649 | 0.596936 | **+0.010434 [0.008739, 0.012202]** |

## 5. 关键对照

- **D256 vs S256-G（同宽度，common mean）**：S256-G 好 **−0.003829 [−0.005299, −0.002261]**。同宽度下局部+全局略优于 dense full attention。
- **S256-G vs S256-L（native global）**：G 好 **−0.014264 [−0.015518, −0.012972]**。global 反馈有稳定增益。
- **S256-G vs S512-G（native global）**：S512-G 差 **+0.009590 [+0.008342, +0.010833]**；S512-G 只训练 3 epoch，不能单独归因给宽度。
- **S256-G vs S512-L（native global）**：S512-L 差 **+0.002042 [+0.000715, +0.003413]**。
- **S512-G vs S512-L（native global）**：L 好 **−0.007548 [−0.009015, −0.006141]**；S512-G 欠训练，G/L 在 512 的比较不公平。
- **D256 vs S512-L（common mean）**：S512-L 好 **−0.004888 [−0.006654, −0.003154]**。
- **最佳 full-chart vs clean baseline**：S256-G global **+0.008406 [0.006720, 0.010038]**；S512-L global +0.010434 [0.008739, 0.012202]。

## 6. BT 对照（相同 embedding，clean baseline）

| 臂 | 读出 | test record | test pair | test macro |
|---|---|---:|---:|---:|
| H4c a20d window24 | mean | **0.576439** | 0.575680 | 0.583657 |
| D256 ep8 | mean | 0.614590 | 0.612963 | 0.618080 |
| S256-G ep2 | mean | 0.609363 | 0.609842 | 0.611611 |
| S256-G ep2 | global | **0.586603** | 0.587101 | 0.590815 |
| S256-L ep1 | mean | 0.614814 | 0.614068 | 0.617270 |
| S256-L ep1 | global | 0.602986 | 0.604403 | 0.606001 |
| S512-G ep0 | mean | 0.614218 | 0.615044 | 0.616587 |
| S512-G ep0 | global | 0.598733 | 0.598789 | 0.603248 |
| S512-L ep2 | mean | 0.613360 | 0.613491 | 0.615951 |
| S512-L ep2 | global | 0.586755 | 0.586562 | 0.592657 |

BT 头一致地比 Gaussian 头好 0.003–0.005；最好 full-chart 的 BT 也只比 clean baseline BT 差约 **0.0102**。

## 7. 解释

1. **full-chart 从头预训练接近但仍未超过 window24**：最好的 S256-G global 差 0.0084 record NLL（CI 排除 0），不是之前 leaky baseline 下的 0.019。以 90 M token、5 epoch 的预算，这个差距不算离谱，但也不支持直接进入昂贵 fine-tune。
2. **同宽度下 sparse G 略好于 dense full**：D256 vs S256-G 的 −0.0038 稳定（CI 排除 0），而且 S256-G 只训练 5 epoch、D256 跑 10 epoch；21k 全注意力没有转化为更好的线性可解码难度。
3. **global 反馈有真实增益**：S256-G vs S256-L 的 −0.0143 很大且 CI 很窄；global token 读全谱并回传给谱面位置是有用的。
4. **native global 读出远好于 mean**：S256-G global 0.5896 vs mean 0.6148；原版方法的读出设计本身贡献了大部分可用信号。
5. **宽度不是主要矛盾**：S512-G 只训练 3 epoch，明显欠拟合；S512-L 5 epoch 也只与 S256-G 接近（0.5917 vs 0.5896）。这个预算下 d=256 更划算。
6. **Gaussian 不如 BT**：BT 头稳定好 0.003–0.005；Gaussian 还更依赖 β 校准。
7. **product baseline 是 leaky**：0.5707 不能作为干净结论；clean baseline 0.5812 才是本报告的比较对象。

## 8. 限制

- 不是 compute-matched：H4c a20d 预训练数据/步数多于本实验的 90 M token；结论只针对这个预算。
- S 臂早停只到 3–5 epoch；S512-G 的 G/L 与宽度比较受欠拟合影响。
- 早停使用旧 val sum 口径；同一 val 集/同一 mask 下趋势可用，但不是绝对 NLL。
- 只跑了一个 seed；CI 已用 player cluster bootstrap，但 run-to-run 方差未估。
- 线性 probe 只有 mean/global 两种固定读出。

## 9. 决策建议

- **不建议**基于这版 full-chart 从头预训练直接进入昂贵的排序 fine-tune；最好的 S256-G global 仍比 clean baseline 差 0.0084，且只训练 5 epoch，证据不足以支撑更大投入。
- 若还要走 full-chart，优先：
  1. 把 S256-G 训练到收敛/更多 epoch（当前 early stop 太早）；
  2. 增加预训练数据或从 a20d 初始化、只扩上下文；
  3. 暂时不要用 d=512 作为第一选择。
- 继续保留 clean H4c window24 作为主参照；product a20d 只能作 leaky 上界。
