# 重叠集上的 Spearman 矩阵：Sunny / Dan / Oracle / 玩家记录

2026-12-09 · 数据与流程同 [vsrg_overlap_oracle.md](vsrg_overlap_oracle.md) · 产物
[results/vsrg_overlap_oracle/](../results/vsrg_overlap_oracle/) · 脚本
[scripts/analyze_vsrg_overlap_oracle.py](../scripts/analyze_vsrg_overlap_oracle.py)

**一句话**：在 39 张速率对齐的重叠图上，**Sunny 与 Dan 的图级 Spearman = 0.948**，
Oracle 与 Dan = 0.909、与 Sunny = 0.904；**玩家记录**（图级 record 等权平均 loss）
与 Oracle = 0.944、与 Sunny = 0.865、与 Dan = 0.845。逐玩家看（record 等权），
**Dan 0.670 > Sunny 0.642**，Oracle 0.737。

---

## 1. 数据

| 项 | 值 |
|---|---|
| 谱面 | 39 张：benchmark 中 rate = 1.0 且被 DCR 玩家打过的图（`expected` 与游玩版本一致） |
| 玩家数据 | `data/processed/step1_full_pairbest.parquet`，31,864 条 (玩家段, 谱面) 记录 / 6,701 个玩家段 |
| 标签来源 | benchmark `expected`（社区 Dan）；Sunny / MinaCalc 来自 `benchmark_signals.parquet` |

## 2. 四个对象

| 对象 | 定义 | 单位 |
|---|---|---|
| **Sunny** | `sunny_star`（osumania_map_analyser 448ed7c，rate 1.0） | 每图一个实数 |
| **Dan** | benchmark `expected`（人工/社区 Dan 标注，rate 1.0 行） | 每图一个实数 |
| **Oracle** | 在玩家两两比较上拟合的无约束 Bradley–Terry，每图一个难度 $b$；即该数据上的 NLL 最优排序（in-sample NLL **0.4536**） | 每图一个实数 |
| **玩家记录** | 原始观测 $(\text{玩家段}, \text{谱面}, \text{loss})$；聚到图级时用 record 等权的平均 loss（另一变体：先减去该玩家段自身均值再平均，去掉玩家强弱） | 每图一个实数（聚合后） |

四个量都是"越高越难"，所以正相关 = 序一致。

## 3. 图级 Spearman（39 张图，两两）

**主表**：玩家记录 = 每图 record 等权平均 loss（`records_raw`）。

| | Sunny | Dan | Oracle | 玩家记录 | MSD |
|---|---:|---:|---:|---:|---:|
| **Sunny** | 1 | **0.948** | 0.904 | 0.865 | 0.755 |
| **Dan** | 0.948 | 1 | **0.909** | 0.845 | 0.754 |
| **Oracle** | 0.904 | 0.909 | 1 | **0.944** | 0.846 |
| **玩家记录** | 0.865 | 0.845 | 0.944 | 1 | 0.720 |
| **MSD** | 0.755 | 0.754 | 0.846 | 0.720 | 1 |

## 4. 逐玩家 Spearman（record 等权）

口径：对每个玩家段，取他在 39 张图中至少 `min_l=10` 张有成绩的图，
$\rho_p = \operatorname{Spearman}(d_{\text{signal}}, \text{loss})$；
**record 等权** = 每个 (玩家, 谱面) 记录等权（按 $l_p$ 加权，即 `spearman_lw`）。
892 个玩家段 / 12,083 条记录。

| 信号 | **record 等权** | macro | Fisher-z |
|---|---:|---:|---:|
| Dan | **0.670** | 0.668 | 0.726 |
| Sunny | **0.642** | 0.639 | 0.694 |
| Oracle | 0.737 | 0.734 | 0.783 |
| MSD | 0.570 | 0.567 | 0.607 |

> 这一行**不是**对称矩阵的一部分：它回答"某个信号的难度序能否解释单个玩家的成绩起伏"，
> 每个玩家各算一个 $\rho_p$ 再按记录数加权，而不是图级向量之间的相关。

## 5. 怎么读

1. **Sunny 与 Dan 高度一致**（0.948）：在这 39 张高难图上，星数和社区 Dan 几乎同序。
2. **Oracle 与 Dan 0.909、与 Sunny 0.904**：玩家行为排出来的难度与两个"专家侧"信号
   都接近，但**没有任何一方是另一方的复制**。
3. **玩家记录与 Oracle 0.944（去均值 0.992）**：Oracle 就是记录的最优排序，这格主要验证
   拟合正确；真正有信息的是**记录与 Dan 0.845、与 Sunny 0.865**——即原始成绩与人工标注
   在图级上有 0.85 左右的秩一致，剩下 ~15% 的分歧。
4. **图级与逐玩家要分开看**：图级上 Oracle 与 Dan 0.909、与 Sunny 0.904（Dan 略高，
   但只差 0.005，在噪声内；而 Sunny 与 Dan 互相 0.948）；逐玩家上 Dan（0.670）高于
   Sunny（0.642）。前者是"39 张图之间的排序"，后者是"每个玩家自己的成绩起伏"，
   两个总体不同，不能互相替代。
5. **MSD 全面偏低**（0.72–0.85 图级、0.57 逐玩家）：在 Malody/StepMania 风格的高难谱上，
   MinaCalc 与这条 4K 社区难度线的吻合度明显弱于 Sunny。

## 6. 限制

- n = 39 张图；图级相关系数的 95% CI 约 ±0.1（见 [vsrg_overlap_oracle.md](vsrg_overlap_oracle.md) §3）。
- 只有 rate = 1.0 的标注可用（DT/NC/HT 的标注描述的是玩家没打过的变速版本）。
- 图级"玩家记录"用平均 loss 时会被"谁打过这张图"污染；去均值变体缓解了这一点，但仍是
  两步估计，不是联合模型。
- Oracle 是**样本内**拟合（同一批记录），它的相关性偏乐观；`min_l=10` 又只保留
  892/6,701 个玩家段（偏重度玩家）。

## 7. 复现

~~~bash
python scripts/analyze_vsrg_overlap_oracle.py \
    --pairbest data/processed/step1_full_pairbest.parquet \
    --out-dir results/vsrg_overlap_oracle
~~~

- 图级矩阵：`results/vsrg_overlap_oracle/spearman_matrix.json`（raw）、
  `spearman_matrix_resid.json`（去玩家均值）
- 逐玩家：`results/vsrg_overlap_oracle/per_player_spearman.json`（min_l = 3/5/10 × 4 个信号）
- 每图数值：`charts_rate1.csv`（39 张，含 b、expected、sunny、msd、md5 标记）

## 8. Oracle 的加权方式（敏感性）

默认 oracle 是**每个比较等权**的 BT MLE。但 39 张图的 pair 数差得很远（**14 – 16,045**，
中位 5,137，最大/最小 = 1146×），热门图的估计会被更多比较拉动。于是把同一套 BT 换个加权重拟合：

| 变体 | 每个 pair 的权重 | 含义 |
|---|---|---|
| **pair**（默认） | 1 | 每个比较等权 |
| **chart** | IPF 平衡到每张图总权重相同 | 每个 chart 等权 |
| **record** | $2/(l_p-1)$ | 每条 (玩家, 谱面) 记录等权 |
| **macro** | $2/(l_p(l_p-1))$ | 每个玩家等权 |

四个变体都在同一批 39 张图、同一批 pair 上重拟合（chart 权重由迭代比例拟合得到，43 轮收敛）。

### 8.1 图级 Spearman

| oracle 变体 | Sunny | Dan | 玩家记录（mean loss） | 玩家记录（去玩家均值） | MSD | 与默认 oracle 的 Spearman |
|---|---:|---:|---:|---:|---:|---:|
| **pair（默认）** | 0.904 | 0.909 | 0.944 | 0.992 | 0.846 | 1 |
| **chart 等权** | **0.886** | **0.896** | **0.934** | 0.986 | 0.856 | **0.995** |
| record 等权 | 0.905 | 0.907 | 0.945 | 0.992 | 0.840 | 0.998 |
| macro（玩家等权） | 0.904 | 0.902 | 0.935 | 0.988 | 0.837 | 0.993 |

### 8.2 逐玩家（record 等权）与 NLL

| oracle 变体 | 逐玩家 lw | macro | NLL（不加权） | NLL（chart 加权） |
|---|---:|---:|---:|---:|
| pair（默认） | **0.737** | 0.734 | **0.4536** | 0.4372 |
| chart 等权 | 0.735 | 0.733 | 0.4559 | **0.4332** |
| record 等权 | 0.734 | 0.732 | 0.4556 | 0.4393 |
| macro | 0.730 | 0.729 | 0.4616 | 0.4459 |

### 8.3 结论

- **排序几乎不动**：四个变体与默认 oracle 的 Spearman 在 **0.993–0.998**；
- 换权重只让图级相关移动 **≤0.02**（chart 等权把 Sunny 0.904→0.886、Dan 0.909→0.896，
  MSD 反而 0.846→0.856），逐玩家 lw 从 0.737 降到 0.730–0.735；
- **原表的结论对 oracle 的加权方式不敏感**：Sunny 与 Dan 谁更贴近 oracle 的排序，
  在四种加权下都不变（Dan 略高）；逐玩家的 Dan > Sunny 也不变；
- 代价与收益符合预期：chart 等权把 chart 加权 NLL 从 0.4372 降到 0.4332，
  但未加权 NLL 从 0.4536 升到 0.4559——它优化的是另一个目标。

产物：`results/vsrg_overlap_oracle/oracle_weighting.json`、
`oracle_weighting_charts.csv`、脚本 [scripts/analyze_vsrg_oracle_weighting.py](../scripts/analyze_vsrg_oracle_weighting.py)。
