# 达标聚合 Stage A 结果（per-token 冻结探针）

**日期** 2026-11-30。**状态** Stage A 完成：λ=1e-3 完整；λ=1e-2 跑到 d100（12 h 超时）。

> 设计：[2026-11-29_accuracy_threshold_pooling.md](plans/2026-11-29_accuracy_threshold_pooling.md) · 实现计划：[2026-11-29_threshold_pooling_implementation.md](plans/2026-11-29_threshold_pooling_implementation.md) · 协议：[rank_protocol.md](rank_protocol.md)。

## 0. 一句话

per-token 冻结探针，λ=1e-3、δ=0.1：test pair NLL **0.570008**，同 token `noteweight` **0.578388**，Δ=**−0.00838**（player cluster CI [−0.00919, −0.00750]）。δ=10 的 `tp_limit` 与 noteweight **逐位一致**（Δ=0，G0 通过）。λ=1e-2 正则更强、更差（d100 0.574963）。Stage B/C 未跑。

## 1. Setup

- **token cache**：train/val/test 13.42M / 1.64M / 2.38M 个 `p_i>0` 位置；fp16 17.9 GB；QC 0；`h.bin` + `index.parquet`。
- **fit pairs**：4,002,449 / 32,209,743（12.4%，按玩家 pair 数比例抽样）；val/test 用全量 pair（408,557 / 3,517,875）。
- **active-set**：noteweight init → 精确 x/A → 固定-A 凸 logistic → 精确 loss 验收 → L-BFGS polish（30 步）。
- **δ 网格** 0.01–1.0 + δ=10；λ=1e-3 / 1e-2；β 在 val 拟合；test 只评一次；长谱按 24 窗块 `P_c` 加权。
- **作业**：12 h TIMEOUT；λ=1e-3 的 8 个 fit 完成（~8 h）；λ=1e-2 完成 d010–d100；d200/d1000/d10000 未跑。

## 2. λ=1e-3 主结果

| arm | val pair NLL | test pair NLL | β | Δ test vs noteweight | player CI |
|---|---:|---:|---:|---:|---|
| noteweight | 0.593676 | 0.578388 | 1.0526 | — | — |
| tp_d010 | 0.591576 | 0.571840 | 0.9910 | −0.006548 | [−0.007708, −0.005454] |
| tp_d020 | 0.590364 | 0.572125 | 1.0036 | −0.006263 | [−0.007294, −0.005187] |
| tp_d035 | 0.589170 | 0.570657 | 1.0046 | −0.007730 | [−0.008638, −0.006887] |
| tp_d050 | 0.588960 | 0.571228 | 1.0060 | −0.007160 | [−0.008100, −0.006210] |
| **tp_d100** | **0.588415** | **0.570008** | 1.0220 | **−0.008379** | [−0.009189, −0.007496] |
| tp_d200 | 0.589132 | 0.570215 | 1.0192 | −0.008173 | [−0.008945, −0.007448] |
| tp_d1000 | 0.592288 | 0.572216 | 1.0132 | −0.006171 | [−0.006634, −0.005710] |
| tp_d10000 | 0.593676 | 0.578389 | 1.0526 | 0.000000 | [0, 0] |

- val 最优 δ=0.1；δ=0.05/0.2 在同一水平；曲线平滑。
- 所有 TP 臂的玩家簇 CI 都不含 0；d100 的图级 CI [−0.014094, −0.003297] 也不含 0。
- δ=10 的 `tp_limit` 与 noteweight 的 val/test/β 全同——G0 端点通过。

## 3. λ=1e-2 partial

| arm | val | test | Δ test vs noteweight |
|---|---:|---:|---:|
| noteweight | 0.602988 | 0.585696 | — |
| tp_d010 | 0.596892 | 0.578030 | −0.007666 |
| tp_d020 | 0.596465 | 0.576792 | −0.008904 |
| tp_d035 | 0.595517 | 0.576399 | −0.009297 |
| tp_d050 | 0.595224 | 0.575636 | −0.010060 |
| tp_d100 | 0.595427 | 0.574963 | −0.010733 |

- λ=1e-2 的 TP 相对自己的 noteweight 提升更大，但**绝对 test NLL 比 λ=1e-3 差 ~0.005**；λ=1e-3 是主结果。
- d200/d1000/d10000 因 12 h 超时未跑，已用补齐作业 14218684 重跑（i64m512u，约 2.5 h，输出到 s1/l1e2_gap/）；λ=1e-2 只作为稳健性检查。

## 4. 抽样与 val/test

- fit pair 是**按玩家 pair 数比例**（近似 pair 均匀），**不按谱长/密度/δ 活跃分层**；val/test **不抽样**（全量）。
- val 比 test 难是 split 组成不同，不是抽样或 per-token 的问题：

| | val | test |
|---|---:|---:|
| 图 | 1,543 | 1,362 |
| 记录 | 55,281 | 136,670 |
| 玩家 | 8,435 | 6,334 |
| pair | 408,557 | 3,517,875 |
| 每玩家 pair 中位数 | 6 | 16 |
| 平均 \|Δloss\| | 0.9098 | 0.9477 |
| \|Δloss\| 中位数 | 0.7596 | 0.7919 |
| >384s 图 | 25 | 39 |

- val 的 pair 更难（平均损失差 0.91 vs 0.95），玩家更多、每玩家 pair 更少；val NLL 是 val 拟合 β 后的样本内最优，test 用该 β；历史窗口级模型同样 val > test（meanl2 0.5926/0.5815，noteweightl2 0.5876/0.5747）。

## 4.5 窗口位置效应（16s 窗口级诊断，用 per-token 头）

> **这是 16 秒窗口级的结果，不是 per-token 的**：`d_window = w·h_window`，`h_window` 是 24 窗均值缓存里的窗均值（all-token 均值）。Stage A 的主结果（`tp_d100` 0.570008 等）是 **per-token** 的：token cache 的 `p_i>0` scoring token + 阈值算子。精确的 per-token p 加权位置效应需要 HPC 的 `h4c_a20d_token_states`；这里只是窗口级诊断。

- **口径**：`d_window = w_tp_d100_l0.001 · h_window`，`h_window` 是 24 窗均值缓存里该窗 valid-frame 均值（等价于 token `d` 的 all-token 均值）；密度 = `n_notes / (valid_frames/100)`；相对位置 = `window_idx/(n_windows-1)`（长图用 `n_windows_all-1`）；每图取 valid 窗的**最后 1/4 − 最前 1/4**；CI 是图级 normal 近似（1.96·sd/√n），不是玩家簇 bootstrap。
- **脚本/日志**：[analyze_window_position.py](../scripts/analyze_window_position.py)；输出 [window_position_effect.txt](../results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/window_position_effect.txt)、[window_position_effect.json](../results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/window_position_effect.json)、[window_position_per_chart.parquet](../results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/window_position_per_chart.parquet)。

短图（≤24 窗，15,653 图）分桶：

| 相对位置 | mean z(d) | 密度/s | mean d | 图数 |
|---|---:|---:|---:|---:|
| 0.0–0.2 | −0.214 | 8.0 | +0.206 | 15,653 |
| 0.2–0.4 | −0.173 | 9.8 | +0.276 | 15,653 |
| 0.4–0.6 | −0.109 | 9.5 | +0.291 | 15,293 |
| 0.6–0.8 | +0.107 | 9.9 | +0.365 | 15,653 |
| 0.8–1.0 | **+0.308** | 9.7 | **+0.483** | 15,653 |

图内最后 1/4 − 最前 1/4：

| split | Δd | 95% CI | Δd>0 比例 | Δ密度 |
|---|---:|---|---:|---:|
| train | +0.250 | [+0.240, +0.260] | 0.663 | +1.5/s |
| val | +0.255 | [+0.224, +0.286] | 0.664 | +1.7/s |
| test | **+0.659** | [+0.611, +0.708] | 0.797 | +3.1/s |
| 长图前 24 窗 | +0.466 | — | 0.698 | +4.0/s |

**结论**：先易后难。`d` 单调上升（z −0.21→+0.31），密度只在首段从 8.0→9.8/s 后走平；test 的“后段更难”比 train/val 强得多（+0.66 vs +0.25，80% 图）。约 1/3 的 train/val 图、1/5 的 test 图是反例（后段不比前段难），但平均被“先易后难”压倒。长图前 24 窗也呈先易后难；曲尾需 token cache 才能覆盖。

**Caveats**：24 窗缓存是 **all-token 均值**，不是 `p_i` 加权 scoring-token 均值（精确版需 HPC 的 `h4c_a20d_token_states`）；长图只覆盖前 24 窗；CI 是图级 normal；step1 loss 是每（玩家, 图）一个标量，**没有逐窗玩家 ACC**；`d` 是冻结头的模型读出，不是玩家表现。

## 5. 与 0.58 的比较

| method | test pair NLL | 说明 |
|---|---:|---|
| Linear（冻结 24 窗 content） | 0.580081 | 官方冻结基线，36.9M 全量拟合 |
| meanl2 | 0.581463 | 4M 冻结探针 |
| noteweightl2 | 0.574732 | 窗口级，4M 冻结探针 |
| per-token noteweight | 0.578388 | 本实验单因素对照，4M |
| **per-token tp_d100** | **0.570008** | 本实验主臂，4M |
| C / D（微调 1M） | 0.57233 / 0.56852 | 微调参照 |

- test pair 集相同（3,517,875），β 都在 val 拟合后冻结，**数值可并排**；但 per-token TP 与 `Linear` 的比较混合了特征粒度、全谱覆盖、4M vs 36.9M 拟合，**不是受控单因素**。
- 干净的结论是 **TP 相对同 token `noteweight` 的 −0.00838**；相对历史 `noteweightl2` 的 −0.0047 是跨粒度参考；相对 C/D 是冻结 vs 微调，Stage B 才是最终对照。
- D（0.56852）仍比 per-token TP 好 0.0015；TP 0.5700 在 C 与 D 之间。

## 6. Artifacts

- 本地/HPC：`results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/`
  - λ=1e-3：`pool_ablation.json`、`pool_paired.json`、10 个 `d_*_l0.001_test.parquet`、`w_*_l0.001.npy`、`iterations_l1e3.jsonl`
  - λ=1e-2 partial：`pool_ablation_l1e2.json`、`pool_paired_l1e2.json`、6 个 `d_*_l0.01_test.parquet`、`w_*_l0.01.npy`
- token cache：`data/processed/h4c_a20d_token_states/`（train/val/test）。
- trace：`active_set_trace_d100_l0.001.json`、`trace_w_*.npy`；汇总脚本 `scripts/summarize_active_set_trace.py`。

## 7. active-set 轨迹（进行中）

固定 \(A_c\) 时 \(x_c\) 是仿射的、logistic 是凸的；**唯一的离散风险是 \(A_c\) 的选择**。所以这里不追“弱约束/零空间”，而是把 \(A\) 的演化和位置曲线的演化记下来。

- **阶段**：noteweight 初始化（\(A=\) 全 token 的凸解）→ 第一轮固定 \(A_0\) 的凸 logistic → 后续重选（每次固定 \(A_k\)）→ 精确 L-BFGS polish。
- **每段指标**（16 s 窗 token 位置段）：`mean_res` = p 加权 \((d_i-\text{chart notemean})\)；`active_share` = 该段占**活跃判定质量** \(\sum_{seg\cap A}p_i/\sum_A p_i\)，即 TP 对该段的直接影响；另报 `active_frac`、`p_share`、`n_active`。
- **两个 A**：`segs_used` 是这一步拟合用的 \(A\)，`segs_new` 是拟合后重选的 \(A\)（下一步用）。

Stage A 已有的证据（`iterations_l1e3.jsonl`，δ=0.1）：outer-0 固定-A 把训练 loss 从 0.60291 压到 0.58225，8 轮后 0.57933——**首轮吃掉大部分增益，后续重选收敛很慢**；8 个 δ 臂全部用满 8 轮（\(A\) 在 8 轮内没有稳定），δ=10 只 1 轮。

作业：`scripts/slurm/h4c_threshold_trace.slurm`（i64m512u，8 核 / 64 GB / 8 h），输出 `s1/active_set_trace_d100_l0.001.json`、`trace_w_{init,fixedA_*,final}.npy`。JSON 改成**每个 stage 后增量落盘**，中途超时也能保留轨迹。

操作教训（本次踩到的）：先在登录节点直跑，50 min 还停在 init 阶段；实测 `token_scores` 在 255k token 上要 19 s（≈13 MB/s），即 `h.bin` 的 memmap 读在 hpc2hdd 上是 I/O 瓶颈，Stage A 之所以 ~68 min/臂是计算节点 page cache 命中。**凡是按 token 全量前向/评估的 fit 一律走 Slurm 计算节点。** 另外 `python … | tee log` 经 ssh 管道在客户端断线后会把输出卡住，改为作业日志（`-o`）直接写文件。

## 8. 下一步

1. **Stage B/C 仍按约定推迟**；本轮只完成算子、token 缓存、Stage A。
2. λ=1e-2 缺 d200/d1000/d10000：已提交补齐作业 14218684（δ=0.2/1.0/10，输出到 `s1/l1e2_gap/`），跑完合并回 `pool_ablation_l1e2.json`。
3. probe 的 13k 图级 Python 循环是慢的主因（8 核仅在 BLAS 生效）；若还要跑 Stage A 变体，先向量化 `chart_scores/active_features/exact_loss_grad`，并把 `pool_ablation.json` 改成每个 fit 后增量写（这次 12 h 超时导致 JSON 丢失，是从日志重建的）。
4. Stage B 需要先修 300k 快照的 optimizer/RNG 保存，再决定两遍反传/checkpoint 与 full-window 显存方案。

## 8. 附：per-token `d_i` 与 Sunny 的诊断（pilot，2026-12-02）

30 张 test 图 / 292 个 16s 窗 / 29,652 个 token。用 `sunnyEstimator` 的 `withGraph:true` 取 `graph.times/values`（逐 note corner 的平滑 D），按 token 时间线性插值得到**瞬时 Sunny**；**局部 Sunny+16** = 窗内 DGraph 均值；**前缀 Sunny** = `[0,t1]` 的均值/最大值。graph star 与 `scores.parquet` 的 `sunny` Spearman = 1.000（同一估计器，sanity check 通过）。

| 层级 | 相关 | Spearman | Pearson |
|---|---|---:|---:|
| token | `d` vs 瞬时 Sunny | +0.133 | +0.158 |
| token | `d` vs 局部 Sunny+16 | +0.084 | +0.083 |
| token | `d` vs 前缀均值 | +0.068 | +0.075 |
| token | `d` vs 前缀峰值 | +0.122 | +0.142 |
| token | `d` vs 窗 `x` | +0.325 | +0.366 |
| token | `d` vs 窗 `notemean` | +0.377 | +0.418 |
| 窗内中心化 | `d_c` vs 瞬时`_c` | +0.129 | +0.162 |
| 窗级 | `notemean` vs 局部 | −0.016 | −0.177 |
| 窗级 | `notemean` vs 前缀均值 | +0.074 | +0.064 |
| 窗级 | `notemean` vs 前缀峰值 | +0.193 | +0.163 |
| 窗级 | `notemean` vs `x` | +0.818 | +0.842 |
| 窗级 | `x` vs 局部 | +0.229 | +0.159 |
| 图级 | `mean_d` vs 整图 Sunny | +0.494 | +0.389 |
| 图级 | 局部均值 vs 整图 Sunny | +0.887 | +0.895 |
| 图内去均值 | `notemean` vs 局部 | −0.149 | −0.331 |
| 图内去均值 | `x` vs 局部 | +0.105 | +0.007 |

**读法**：`d` 的图级均值有难度信号（+0.49），但窗级/瞬时几乎不跟 Sunny（+0.13）；窗内 token 变化对瞬时 Sunny 也只有 +0.13。窗级 `x` 比 `notemean` 更能反映局部 Sunny（+0.23 vs −0.02），说明“难子集阈值”聚合到了 mean d 丢掉的局部硬度；前缀峰值（+0.12）略好于前缀均值（+0.07）。

**限制**：30 图（排序后的前 30 张 test）、单 split、16s 窗、DGraph 已平滑、token 时间线性插值，不能外推。下一步：全 test/val、按 note corner 对齐、8s 段、用瞬时 Sunny 做线性 probe 看可解码性。

