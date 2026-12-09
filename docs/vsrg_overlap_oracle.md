# VSRG benchmark × DCR 玩家行为：**速率对齐**后的重叠集上，oracle 排序与人工 Dan 的相关性

> 四者（Sunny / Dan / Oracle / 玩家记录）的两两 Spearman 见
> [vsrg_overlap_spearman.md](vsrg_overlap_spearman.md)。

2026-12-07 · 产物 [results/vsrg_overlap_oracle/](../results/vsrg_overlap_oracle/) · 脚本
[scripts/analyze_vsrg_overlap_oracle.py](../scripts/analyze_vsrg_overlap_oracle.py)

**一句话**：播放数据只保留 CL（`MOD_WHITELIST = "CL"`，DT/NC/HT 全被拒），所以行为数据里
每一行都是 **rate 1.0** 的游玩。把 benchmark 中 `rate != 1.0` 的标注全部剔除后，
重叠图从 202 张降到 **39 张**（其中 37 张的 `.osu` md5 与本地缓存完全一致）。
在这批图上游玩行为拟合出的 **NLL 最优（oracle）排序与人工 Dan 的 Spearman = 0.909**
（95% CI [0.789, 0.964]），md5 严格对齐的 37 张上为 **0.922** [0.810, 0.971]。

---

## 1. 为什么必须先按 rate 过滤

- `preprocess/README.md` 与 `scripts/step0_preprocess.py`：canonical mods 之后
  `keep <=> canon == {CL}`，**DT/NC/HT（不同 rate ⇒ 不同谱面）一律拒绝**。
  所以 DCR 的 play 表里没有变速游玩，全部是原速。
- benchmark 的 `rate` 不是新 `.osu` 文件，而是把同一份谱面按该速率交给算法打分；
  `osu_md5` 在 rate ≠ 1 的行上大量与本地谱面不一致（抽查 172 行，72 行 md5 不同）。
- 因此`expected` 只在 `rate == 1.0` 的行上描述"玩家实际打的那份谱"。
  202 个被玩过的 bid 里，只有 **39** 个带 rate 1.0 标注；其余 163 个的标注描述的是
  变速版本，不能与行为数据对齐。

`.osu` 一致性核对（39 行）：**37 行 md5 与 `data/osu_cache/<bid>.osu` 完全相同**，
1 行 mismatch（bid 3353155）、1 行本地无缓存。严格集 = 37 张。

## 2. 方法与 oracle

同一玩家段（`player_id_base` + `player_seg`）内的一对图 $(i,j)$：
$P(i \text{ 更好}) = \sigma(b_j - b_i)$，无约束 Bradley–Terry 拟合每图难度 $b$
（玩家能力在段内相消）。$b$ 就是该图集上 **NLL 最低的排序**，即 oracle。

| 口径 | 图 | 行 | 玩家段 | 比较 | in-sample NLL | 换玩家评估 | 拆分半可靠 |
|---|---:|---:|---:|---:|---:|---:|---:|
| rate = 1.0 | 39 | 31,864 | 6,701 | 120,624 | **0.4536** | 0.4609 | 0.997 |
| rate = 1.0 + md5 一致 | 37 | 30,427 | 6,675 | 108,292 | **0.4603** | 0.4570 | 0.995 |

> 0.45–0.46 就是这 39 张图上的理论下限；它低于仓库常见的 0.49–0.56，是因为图集同质、
> 玩家集中在打过这些高难图的人里，不是"比 oracle 还好"。

## 3. 相关性

### 3.1 rate = 1.0（n = 39）

| 对比 | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| **oracle 排序 vs 人工 Dan** | **0.909** | [0.789, 0.964] | 0.859 |
| oracle vs Sunny star | 0.904 | [0.779, 0.958] | 0.934 |
| oracle vs MinaCalc msd_overall | 0.846 | [0.694, 0.923] | 0.866 |
| Sunny star vs 人工 Dan | **0.948** | [0.879, 0.978] | — |
| msd_overall vs 人工 Dan | 0.754 | [0.556, 0.872] | — |

### 3.2 rate = 1.0 + md5 一致（n = 37）

| 对比 | Spearman | 95% CI | Pearson |
|---|---:|---|---:|
| **oracle 排序 vs 人工 Dan** | **0.922** | [0.810, 0.971] | 0.866 |
| oracle vs Sunny star | 0.926 | [0.826, 0.967] | 0.943 |
| oracle vs msd_overall | 0.859 | [0.702, 0.933] | 0.871 |
| Sunny star vs 人工 Dan | 0.949 | [0.879, 0.978] | — |
| msd_overall vs 人工 Dan | 0.795 | [0.608, 0.889] | — |

![scatter](../results/vsrg_overlap_oracle/scatter.png)

## 4. 稳健性（不同玩家总体）

| pairbest | rate=1.0 图数 | oracle NLL | oracle vs Dan | Sunny vs Dan |
|---|---:|---:|---:|---:|
| full（20,945 图） | 39（md5 37） | 0.4536（0.4603） | 0.909（0.922） | 0.948（0.949） |
| 10k（16,061 图） | 38（md5 37） | 0.4536（0.4603） | 0.917（0.922） | 0.949（0.949） |
| randommerge（20,501 图） | 39（md5 37） | 0.4260（0.4266） | 0.928（0.941） | 0.948（0.949） |

三套玩家总体、两种对齐口径都给出 **0.91–0.94**。

## 5. 与"不按 rate 过滤"的差别

不剔除变速标注时（202 张图）：oracle vs 人工 Dan 只有 **0.593**，Sunny 0.878。
剔除后 oracle 升到 **0.91–0.92**，与 Sunny（0.95）基本同量级。
也就是说，先前 0.59 的低相关**主要是速率标签与游玩版本错配造成的**，而不是玩家行为
学不到 Dan。

## 6. 能说 / 不能说

能说：

- 在速率一致的 39 张（严格 37 张）图上，**玩家行为的理论最优排序与人工 Dan 的秩相关约 0.91–0.92**，
  与 Sunny 的 0.95 接近。
- 重叠本身很小：benchmark 1,116 个 bid 中只有 39 个同时满足"被玩过 + rate 1.0"。

不能说：

- 不能用这 39 张图推断 benchmark 全量或 DCR 主指标；n 小，CI 仍然宽（±0.10 左右）。
- $b$ 是 ACC 序上的 BT 潜变量，只保证单调；0.91 是秩相关，不是 Dan 的校准误差。
- 剩下 163 个被玩过但只有变速标注的 bid 仍然无法使用；要利用它们需要给每个 rate 单独
  的 label（或把 b 按 rate 建模），本轮没做。

## 7. 复现

~~~bash
python scripts/analyze_vsrg_overlap_oracle.py \
    --pairbest data/processed/step1_full_pairbest.parquet \
    --out-dir results/vsrg_overlap_oracle
python scripts/analyze_vsrg_overlap_oracle.py \
    --pairbest data/processed/step1_10k_pairbest.parquet \
    --out-dir results/vsrg_overlap_oracle/10k
python scripts/analyze_vsrg_overlap_oracle.py \
    --pairbest data/processed/step1_randommerge_pairbest.parquet \
    --out-dir results/vsrg_overlap_oracle/randommerge
~~~

产物：`summary.json`、`summary.md`、`charts.csv`（37 张严格集）、`charts_rate1.csv`（39 张）。

## 8. 逐玩家 Spearman（record 等权）

口径：对每个玩家段，取他在重叠图上至少 `min_l` 张有成绩的图，
$\rho_p = \operatorname{Spearman}(d_{\text{signal}}, \text{loss})$（loss 越大越难，正相关 = 该信号的序与玩家自己的表现序一致）。
**record 等权** = 每个 (玩家, 谱面) 记录等权，即按 $l_p$ 加权（仓库里的 `spearman_lw`）；
macro 是每个玩家等权。

数据：rate=1.0 的 39 张重叠图（full pairbest，`min_l=10` → 892 个玩家段 / 12,083 条记录）。

| 信号 | record 等权 (lw) | macro | Fisher-z |
|---|---:|---:|---:|
| **Sunny star** | **0.642** | 0.639 | 0.694 |
| **人工 Dan（expected）** | **0.670** | 0.668 | 0.726 |
| oracle $b$（参考上限） | 0.737 | 0.734 | 0.783 |
| MinaCalc msd_overall | 0.570 | 0.567 | 0.607 |

敏感性与稳健性（lw）：

| 口径 | n 玩家 | Sunny | Dan | oracle |
|---|---:|---:|---:|---:|
| min_l=3 | 4,002 | 0.627 | 0.658 | 0.708 |
| min_l=5 | 2,572 | 0.636 | 0.664 | 0.719 |
| min_l=10（主） | 892 | 0.642 | 0.670 | 0.737 |
| md5 严格 37 张 | 815 | 0.644 | 0.672 | 0.728 |
| 10k（39 张） | 889 | 0.642 | 0.671 | 0.737 |
| randommerge（39 张） | 46 | 0.680 | 0.714 | 0.750 |

读法：**逐玩家看，人工 Dan 略好于 Sunny（0.670 vs 0.642）；两者都低于 oracle 的 0.737**。
注意这与第 3 节的**图级**相关（Sunny 0.948 > Dan 0.909）方向相反：Sunny 更能复现 39 张图之间的
Dan 排序，但 Dan 标签更能解释单个玩家在图上成绩的起伏。