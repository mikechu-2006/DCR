# 整谱读出池化审计与修正（2026-12-04）

## 1. 结论

旧版整谱 extractor 的判定权重坐标是错的：先按 [start_frame, end_frame) 裁谱，再把整张谱的判定按原坐标写进裁剪后的 token 序列；超出片段末尾的判定被挤到最后一个 token。所有 mean（逐 token 判定加权）读出都必须重算；native global 读出基本不受影响。

修正后复算测试集（1,357 张谱，1,380 段）：

| 指标 | 旧实现 | 修正后 |
|---|---:|---:|
| 判定权重落在段最后一个 token 的比例 | 10.3058% | 0.0591% |
| 判定权重发生变化的测试谱 | 690 / 1,357 | — |
| 测试段判定质量总和 | 3,590,181 | 3,341,417 |

## 2. 根因

- [dcr/full_chart_data.py](../dcr/full_chart_data.py) 的 judgement_mass 直接把全局事件坐标 e.t // 2 写进长度为 n_tokens 的片段数组，没有减去 start_frame，也没有丢弃越界事件。
- [scripts/extract_full_chart_embed.py](../scripts/extract_full_chart_embed.py) 调用时只传 events 和 nt，因此每个片段都拿到整张谱的判定质量，越界部分全部压到最后一个 token。

## 3. 修正

judgement_mass 现在接受 start_frame / end_frame：

- 事件位置先减 start_frame 再转成片段内 token；
- 不在 [start_frame, end_frame) 的 onset / hold 端点直接丢弃，不再 clip 到最后一个 token；
- tap 记 1.0；hold 头尾各 0.5，跨片段边界时只计落在本片段的那一端。

extractor 现在按段传入坐标，并输出三种 chart 向量：

- z：判定加权均值，sum_i p_i h_i / sum_i p_i；
- zmean：有效 token 均值，sum_i h_i / N_valid；
- zg：S 臂 32 个 global token 的均值（单段谱不受 p 影响）。

多段谱的 chart 级池化改为先累加原始 sum，最后一次归一化，避免旧实现“每段先 L2 再按质量平均”的二次加权。

## 4. a20d baseline 的池化口径

现有 data/processed/chart_content_d2v_a20d_full_window24.parquet 的实际内容是有效 token 均值（valid-token mean），不是结果文档里写的 judgement-weighted。用 24 窗向量按 valid token 数加权可以逐位复现该 parquet（test 1,362 张 cos = 1.000000）。

因此：

- clean baseline 的旧数 0.581221 对应 valid-token mean；
- 新脚本 scripts/build_a20d_window_baseline.py 同时产出 z（判定加权）和 zmean（有效均值）；
- zmean 直接复用上述 parquet，保证与旧 baseline 逐位一致；z 用每个 16 s 窗的判定质量重算，长谱若超过 24 窗会记录 covered_frames，子集分析时单独处理。

按与 5 臂相同的 2M train pairs、lam=1e-4/1e-3、同一 z-score 口径重跑：

| 池化 | 头 | test record（full-val β） | test record（clean-val β） |
|---|---|---:|---:|
| valid-token mean | Gaussian | **0.580008** | **0.579681** |
| valid-token mean | BT | **0.576543** | **0.575863** |
| judgement-weight | Gaussian | 0.586030 | 0.586055 |
| judgement-weight | BT | 0.584093 | 0.584054 |

旧 0.581221 / 0.576439 与新数差 0.001–0.0018，来自 z-score/拟合网格和 embedding 覆盖的细微差别；新数才是与 5 臂同协议的对照。**judgement 池化在 a20d 上反而差 0.006–0.008，不能拿 0.5800 去比 full-chart 的 judgement mean。**

## 5. clean 范围

- a20d 预训练清单与 test 零重叠；
- val 1,450 张里有 1,116 张在 SSL 预训练中见过；
- 只用 334 张未见 val 谱重拟合温度（保留原线性头），基线仍领先：BT 0.57571 对 S256-G global 0.58921。

所以“clean”只对 test 成立；val 校准需要单独报 clean-val 版本。

## 6. 子组

用户给出的 BT 事后诊断（G 减 baseline，Δ record NLL）：

| 子组 | baseline | S256-G global | Δ |
|---|---:|---:|---:|
| 全体 | 0.57644 | 0.58660 | +0.01016 |
| 至少一张谱 300–500 s | 0.56055 | 0.57625 | +0.01570 |
| 两张都完整保留、各只编码成一段 | 0.58211 | 0.58122 | −0.00089 |

最后一行 175,988 个比较，配对 95% 区间 [−0.00384, +0.00188]。差距随谱集变化很大；长谱子组更差，没有“整谱模型已在最长谱上占优”的证据。保留完整本身也是筛选条件，不能把差距全归给裁剪。

## 7. 重跑状态（已完成）

- 5 臂修正 embedding 已重抽（12,964 train / 1,450 val / 1,357 test）；
- 5 臂 × 双池化 × Gaussian/BT（含 clean-val）已跑完；
- 修正后主表见 [full_chart_pretrain_linear_probe_results_v2.md](full_chart_pretrain_linear_probe_results_v2.md)；
- 旧 v1 的 mean 行已标作废。

关键修正结果：

- S512-L judgement mean + BT = **0.569997**，比 baseline 0.576543 好 **−0.006565 [−0.008294, −0.004829]**；
- S256-G = 0.576680（+0.000137，CI 含 0），S256-L = 0.576176（−0.000349，CI 含 0）；
- D256 = 0.579139（+0.002605，CI 排除 0）；
- S256-G global = 0.586782，比修正后的 mean 差 +0.0101；旧“global 最好”是 mean 被压到段尾的假象。
