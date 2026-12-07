# 整谱 S512-L 读出实验：方法与运行记录

2026-12-05 · 关联结果文档：[full_chart_readout_residual_results.md](full_chart_readout_residual_results.md)

本文记录这一轮读出实验的**方法与可复现细节**：数据口径、特征与池化、配对与损失、各实验臂定义、实现入口、HPC 作业记录、遇到的问题与修复。结果数字与解释见结果文档。

## 1. 目的

冻结 S512-L（step 9307），只训练整谱读出，回答：

1. 判定加权均值的线性 BT 头（v2 的 0.569997）是不是当前表示的瓶颈？（B）
2. 汇总之前的谱内 token 权重能不能学出来？（C）
3. 32 个 global token 是否携带判定均值之外的信息？线性/非线性头分别能读出多少？（D1/D2/D3）
4. 这些信息能否叠加到非线性均值之上？（BG、BL、BD3、D1-on-B OOF）

## 2. 数据与划分

- cohort：fixed180_a995，ACC ∈ [0.90, 0.995] 的玩家段 × 谱面记录；loss = log(1−ACC)，越高越难。
- split 表：`data/processed/step1_h4c_fixed180_a995_split.parquet`
  - train 406,798 行 / 13,035 图 / 33,760 玩家 / 9.15M within-player comparisons
  - val 39,367 行 / 1,459 图 / 96,189 pairs（玩家在 train 中出现过、谱面与 train 不重叠）
  - test 102,782 行 / 1,357 图 / 838,959 pairs（玩家与谱面都与 train 不重叠）
  - train/test 是**双重冷启动**（玩家交集 0、谱面交集 0）。
- 与 P4 的关系：本轮用 a995（fixed180 线在 SOTA reproduction 与 v2 中使用的口径）。P4 的 `step1_h4c_fixed180_a995_p4split_s1.parquet` 会保持 test **逐行不变**，但把 train 缩到 6×6 块（156,772 行 / 2.28M comparisons）、val 改为新玩家×新谱（73,917 行 / 4,831 图 / 762,010 pairs）。若要 P4 数字，需要用同一套脚本在 P4 pairs 上重拟合；test 侧指标可直接比较。
- 特征来源：`.../s512l/s0/post_v2/emb/emb_{train,val,test}.npz`（修正池化后的重抽版本），含 `ids, z, zmean, zg, mass, ntok` 等字段。

## 3. 特征与池化

设最后层谱面 token 为 `h_i`、判定质量为 `p_i`（tap 1.0；hold 头/尾各 0.5）：

| 字段 | 定义 | 用途 |
|---|---|---|
| `z` | `Σ p_i h_i / Σ p_i`，多段先累加原始和后统一归一化 | A/B/C/D 的均值视图 |
| `zmean` | 所有有效 token 等权平均 `(1/N) Σ h_i` | D3z / BD3z 的对照视图 |
| `zg` | 32 个 global token 的均值 | D1/D2/D3/BG/BL/BD3 的全局视图 |

所有向量先 L2 归一化，再用 **train split** 的逐维均值/方差做 z-score；`zg`、`zmean` 各自独立标准化。z-score 统计量只来自同时出现在 split 表和 embedding 里的 train 图。

## 4. 配对、目标与校准

- 配对：`fit_core_readout.pair_arrays`，只取同玩家两张谱；`y = 1{loss_A < loss_B}`（平局 0.5）；每个玩家的 pair 权重 `n_p / take_p`（记录加权）。train 采样 2,000,000 pairs（seed 0），val/test 全量。
- 线性臂：加权 BT（加权 BCE），L2 正则；λ ∈ {1e-4, 1e-3} 按 val record NLL 选，L-BFGS（maxiter 100）。
- MLP 臂：同 BT 目标，AdamW lr=1e-3、wd=1e-4、batch 8192 pairs、最多 40 epoch、val record 早停（patience 6）、梯度裁剪 1.0；末层零初始化，从底座分数出发。
- 校准：β 在 val 上拟合后冻结到 test；另报 clean-val（334 张 SSL 未见谱）β 下的 test record。
- 统计：`player_id_base` 聚类配对 bootstrap，2,000 次，95% CI；比较对象是该轮的参照臂（A 或 B）。

## 5. 实验臂

| 臂 | 分数 | 可训练量 | 训练方式 |
|---|---|---|---|
| A | `w_Aᵀẑ` | 512 | 线性 BT，λ=1e-3 |
| B | `w_Aᵀẑ + f(ẑ)` | 66k | 残差 MLP，3 seeds |
| C | `w_Aᵀ L2((Σ α_i h_i))`，`α=softmax(log p_i + uᵀLN(h_i))` | 512（u） | 只训 u，冻结 A 头，L-BFGS |
| D1 | `w_Aᵀẑ + w_gᵀĝ` | 512（w_g） | w_h 冻结，λ 网格 |
| D2 | `[w_h;w_g]ᵀ[ẑ;ĝ]` | 1024 | 从 (w_A, 0) 联合拟合 |
| D3 | `w_Aᵀẑ + h(ĝ)` | 66k | 全局残差 MLP，3 seeds |
| BL | `w_Aᵀẑ + f(ẑ) + w_gᵀĝ` | 66k+512 | 联合训练，线性分支从 0 |
| BD3 | `w_Aᵀẑ + f(ẑ) + h(ĝ)` | 132k | 联合训练，两支末层零初始化 |
| BG* | `w_Aᵀẑ + f([ẑ;ĝ])` | 66k | 拼接输入的联合 MLP（探索臂） |
| D3z / BD3z | 把 ĝ 换成 `m̂=zmean` | 同 D3/BD3 | 等容量特异性对照 |
| D3shuf / D3rand | 打乱 ĝ / 随机高斯 | 同 D3 | 健全性对照 |

*BG 只作为探索对照，不在正式表。

C 的 `u=0` 精确等于 A；D1-on-B 另做 **chart-fold cross-fitting**：5/10 折按 train 谱面划分，每折用"两端谱面都不在本折"的 pair 训练同配方 B_k，给本折谱面打样本外分数，再在 OOF pairs 上拟合 `w_g`。

## 6. 实现

| 内容 | 入口 |
|---|---|
| A/B/D1/D2 与通用残差头训练 | [fit_readout_arms.py](../scripts/fit_readout_arms.py) |
| C（学习 token 权重） | [fit_learned_token_weights.py](../scripts/fit_learned_token_weights.py) |
| D1-on-B cross-fitting | [fit_global_residual_oof.py](../scripts/fit_global_residual_oof.py)、[fit_global_residual_oof2.py](../scripts/fit_global_residual_oof2.py) |
| D3/BL/BD3 与对照 | [fit_readout_d3.py](../scripts/fit_readout_d3.py) |
| token 状态抽取 | [extract_full_chart_token_states.py](../scripts/extract_full_chart_token_states.py) |
| CPU 稀疏前向 | [full_chart_cpu.py](../dcr/full_chart_cpu.py) |
| 配对 bootstrap | [paired_bootstrap_scores.py](../scripts/paired_bootstrap_scores.py) |

### 6.1 token cache（C 用）

`h_s{K}.bin`（fp16, [N,512]，按谱面连续）+ `index_s{K}.parquet`（beatmap_id, segment_idx, token_idx, p_i, row）+ `charts_s{K}.parquet`（beatmap_id, split, row_start, n_rows, mass, n_segments）+ `manifest_s{K}.json`。只存 `p_i>0` 的 token；按 `beatmap_id % 64` 分片，一张谱不跨片。

### 6.2 CPU 稀疏前向

GPU 队列不可用时，用显式 banded attention 在 CPU 上跑 S512-L：局部 ±128 用 query-block（512）分块 + 带内掩码；L 臂的 global token 对全谱做 full attention；其余块结构（LayerNorm、FFN、残差）复用模型参数。逐层与原生稀疏前向逐位一致（cos 1.0，maxabs 2e-6），池化向量与 post_v2 的 `z` 余弦 0.999997。

## 7. 运行记录（2026-12-05，HPC aiaa3111_l01_008）

| 时间 | 作业 | 分区 | 内容 | 时长 | 产物 |
|---|---|---|---|---|---|
| 11:20–11:26 | 14341777 | emergency_cpu (16c) | A/B/D1/D2 + clean-val | 350 s | `readout_arms/{A,B,D1,D2}` |
| 12:35–14:31 | 14342455 | emergency_cpu (8×64c) | token cache（bf16，含 NaN bug） | ~116 min | `token_states_bad_nan`（作废，保留） |
| 14:33 | 14342456 | emergency_cpu (32c) | C 第一次 | 立即失败（NaN 谱） | — |
| 14:39–16:21 | 14346366 | emergency_cpu (8×64c) | token cache（修复版） | ~102 min | `token_states_v2`（18 GB） |
| 16:21–19:08 | 14346375 | emergency_cpu (32c) | C（3 λ × L-BFGS） | 10,038 s | `readout_arms/C` |
| 19:41–19:55 | 14353524 | emergency_cpu (32c) | D1-on-B OOF（5 折 + 对照） | 838 s | `readout_arms/D1B` |
| 20:00–20:11 | 14354163 | emergency_cpu (32c) | D1-on-B OOF（10 折 + 跨 seed 迁移） | 633 s | `readout_arms/D1B2` |
| 21:59–22:15 | 14357923 | emergency_cpu (32c) | D3/BL/BD3 + 对照（17 次训练） | 906 s | `readout_arms/D3` |
| 本地 | — | 本机 8c | a20d 基线 B 头对照、二次特征、BG、bootstrap | 数分钟–8 分钟 | `/tmp/base_a20d_arms`、`/tmp/bd_joint` 等 |

GPU 侧：A800 队列当天全部占满，多次提交（14341778/14341916/14341921）均未启动即取消；改走 CPU 分片。C 的 token cache 与训练均未使用 GPU。

## 8. 结果索引

主表与逐臂解释见 [结果文档](full_chart_readout_residual_results.md)；关键数字：

- A 0.569997；B 0.546739（Δ −0.023237）；C 0.565812（−0.004186）；D1 0.565443（−0.004547）；D2 0.567285（−0.002717）。
- D3 0.561975（−0.007983 vs A；−0.003436 vs D1）；D3z 0.555014。
- BL 0.546209（−0.000520 vs B）；BD3 0.546883（+0.000159）；BD3z 0.542725（−0.003994）。
- a20d 基线套 B 头：0.576438 → 0.560223（−0.016191）。
- D1-on-B cross-fitting：5 折 +0.000308、10 折 −0.000436、zmean 10 折 −0.000984、in-sample（泄漏）−0.004300、迁移到集成 −0.001310。
- D1-vs-A 的 OOF 自检：−0.003289。

## 9. 复现

    # A/B/D1/D2
    sbatch scripts/slurm/full_chart_arms_cpu.slurm
    # token cache（CPU，64 分片，bf16，banded attention）
    sbatch scripts/slurm/full_chart_token_cpu.slurm
    # C
    sbatch scripts/slurm/full_chart_armC_cpu.slurm
    # D1-on-B cross-fitting
    sbatch scripts/slurm/full_chart_d1b_cpu.slurm
    sbatch scripts/slurm/full_chart_d1b2_cpu.slurm
    # D3/BL/BD3
    sbatch scripts/slurm/full_chart_d3_cpu.slurm

    # 本地汇总（示例）
    python scripts/paired_bootstrap_scores.py \
      --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
      --score A=.../A/scores_val.parquet,.../A/scores_test.parquet \
      --score B=.../B/ensemble/scores_val.parquet,.../B/ensemble/scores_test.parquet \
      --ref A --reps 2000 --out bootstrap.json

## 10. 问题与修复记录

1. **GPU 队列**：A800 分区当天 96 张卡全部占用，待启动估计被推到次日；debug 被 `MaxJobsPerAccount` 挡住。改走 CPU：64 分片 × 64 核，bf16，总耗时约 100 分钟。
2. **torch.compile(flex_attention) 的 CPU codegen bug**：长序列触发 `cur_kvSplitSize7` 未声明；关 `split_reductions` 只对部分形状有效。最终不使用 compile，改为显式 banded attention。
3. **padding 导致的 NaN**：batch 内较短样本的无效位置用 `-inf` 掩码，softmax 全 -inf 产生 NaN；注意力矩阵中的 `0×NaN` 又污染有效 token。修复为有限大负数 `-1e30`，无效行退化为均匀分布但不再产生 NaN。修复后混合长度 batch 的池化向量与存储 `z` 余弦 0.9999968。坏缓存重命名为 `token_states_bad_nan`。
4. **val 上拟合全局残差的灾难性过拟合**：`base=B_val`、96k val pairs 上拟合 `w_g` 得到 val 0.5156、test 0.6111。任何在 val 上拟合读出的做法都不可用。
5. **in-sample 残差泄漏**：在 B 的 train 分数上拟合 `w_g` 得到 test −0.0043 的假增益，但 val 不复现、跨 seed 不稳定。正式结论以 chart-fold OOF 为准。
6. **a995 vs P4**：本轮用 a995（fixed180 线口径），test 与 P4 逐行相同；若要 P4 数字需在 P4 pairs 上重拟合。
7. **C 的正则**：λ=1e-2 明显最好（val 0.5771 vs 1e-3 的 0.5795），512 维的 u 在 2M pairs 上容易被噪声带动。

## 11. 限制

- 单 encoder checkpoint（S512-L ep2）、单 pair 采样 seed；B/D3 的 MLP 有 0.004–0.008 的 seed 离散度，报告以 3-seed 集成为主。
- 早停、λ、β 都依赖同一个 val（1,450 图、96k pairs）；test 只用一次。
- C 用冻结的 A 线性头；D1-on-B 的 OOF 折模型训练 64%（5 折）或 81%（10 折）pairs，和完整 B 不完全同分布。
- 300–500 s 子组只报点估计，未做子组内配对 bootstrap。
