# Gaussian logloss：用连续 loss 差替代 BT 符号

2026-12-03 · 方法 + 结果 · 对应 `scripts/probe_continuous_loss.py`

> **一句话**：把 pairwise BT 的“只看胜负符号”换成“看 `y = ℓ_B − ℓ_A` 的连续幅度”的 Gaussian 似然，在 H4c s1 上 test pair NLL 稳定改善（5/5 seeds），但 val 同步变差（5/5 seeds）；当前是 split-specific 信号，且部分来自 β 重标定，不能直接进主线。

---

## 0. 符号与标签约定

仓库存的标签是

$$
\ell_{p,C} = \log(1 - \mathrm{ACC}_{p,C}),
$$

它是负值，**越高越难**（ACC 越低）。同玩家 pair `(p, A, B)` 定义

$$
y = \ell_{p,B} - \ell_{p,A}.
$$

- `y > 0` 表示 B 更难；
- `y < 0` 表示 A 更难；
- `y = 0` 为 tie。

> 如果你写的是 `l = −log(1−ACC)`（正值，越高越容易），那么目标应写成 `y = l_A − l_B`，否则符号会反。本文与代码统一使用仓库的 `ℓ = log(1−ACC)`。

---

## 1. 动机：BT 丢掉的东西

同玩家 pair 的 BT 只使用符号：

$$
y^{\mathrm{sign}} =
\begin{cases}
1 & y > 0 \\
0.5 & y = 0 \\
0 & y < 0
\end{cases}
$$

$$
\mathcal L_{\mathrm{BT}}
= \frac{1}{N}\sum_n \left[\log(1+e^{u_n}) - y^{\mathrm{sign}}_n u_n\right]
+ \lambda\|w\|^2,
\qquad
u_n = \beta\,(x_{B_n}-x_{A_n}).
$$

它丢掉了：

1. **幅度**：差 0.1% 和差 5% 在 BT 里权重一样；
2. **玩家能力**：同玩家 pair 中玩家主效应抵消，但玩家×谱面交互仍在；
3. **分布信息**：一个硬 spike 的谱和均匀难的谱可能平均难度相同，但 `y` 的分布不同。

Gaussian logloss 的假设是：**`y` 的幅度包含符号之外的信息**。它不改变模型、聚合器和评测指标，只改变训练目标。

---

## 2. 模型与聚合

### 2.1 局部头

$$
d_i = w^\top h_i,
$$

其中 `h_i` 是冻结的 a20d 0.6 s core 向量（512 维），`w` 是共享线性头。E2 历史修正 `s_i` 作为固定 offset：

$$
r_i = d_i + s_i.
$$

### 2.2 图级聚合

**均值**：

$$
x_C = \frac{\sum_i p_i r_i}{\sum_i p_i}.
$$

**阈值聚合**：

$$
x_C = \max_{k:W_k>0}\frac{S_k - \delta P_C}{W_k},
$$

其中 `p_i` 是判定质量，`c_i=1`，`w_i=p_i c_i`，`P_C=\sum_i p_i`，`W_k=\sum_{j\le k}w_j`，`S_k=\sum_{j\le k}w_j r_{(j)}`，`r_{(j)}` 按降序排列。

活跃集：

$$
A_C = \{i: r_i > x_C\}.
$$

固定 `A_C` 时，阈值分数是仿射的：

$$
x_C = \frac{\sum_{i\in A_C} p_i r_i - \delta P_C}{\sum_{i\in A_C} p_i}.
$$

代码里 `active_features_s` 把它写成

$$
x_C = w^\top X_C + \mathrm{off}_C,
\qquad
X_C = \frac{\sum_{i\in A_C} p_i h_i}{P_{A_C}},
\qquad
\mathrm{off}_C = \frac{\sum_{i\in A_C} p_i s_i - \delta P_C}{P_{A_C}}.
$$

---

## 3. 损失

### 3.1 训练尺度

连续 loss 需要一个尺度，否则 `y` 和 `\Delta x` 不同阶，L2 的相对权重会失控。代码用**初始化时刻的固定尺度**：

$$
s_y = \mathrm{std}(y),
\qquad
u_0 = x^{(0)}_{B} - x^{(0)}_{A},
\qquad
\beta_{\mathrm{train}} = \frac{s_y}{\mathrm{std}(u_0)}.
$$

其中 `x^{(0)}` 是 noteweight 初始化 `w0` 给出的分数。`\beta_{\mathrm{train}}` 在拟合中固定，不参与优化；评测时的 `\beta` 仍然独立地在 val 上拟合。

标准化残差：

$$
r_n = \frac{y_n - \beta_{\mathrm{train}}\,\Delta x_n}{s_y},
\qquad
\Delta x_n = x_{B_n} - x_{A_n}.
$$

### 3.2 Gaussian

$$
\mathcal L_{\mathrm{G}}
= \frac{1}{N}\sum_n r_n^2 + \lambda\|w\|^2.
$$

这等价于以 `\sigma=s_y` 的 Gaussian NLL 去掉常数项 `\log s_y` 和因子 `1/2`；不影响 argmin。

梯度（固定活跃集时 `x=Xw+\mathrm{off}`）：

$$
\frac{\partial \mathcal L_{\mathrm{G}}}{\partial w}
= -\frac{2\beta_{\mathrm{train}}}{N s_y}
\sum_n r_n\,(X_{B_n}-X_{A_n})
+ 2\lambda w.
$$

### 3.3 Huber

$$
\mathcal L_{\mathrm{H}}
= \frac{1}{N}\sum_n \mathrm{Huber}(r_n;\delta_h)
+ \lambda\|w\|^2,
$$

$$
\mathrm{Huber}(r;\delta)=
\begin{cases}
\frac12 r^2 & |r|\le\delta \\
\delta(|r|-\frac12\delta) & |r|>\delta
\end{cases}
$$

梯度：

$$
\frac{\partial \mathcal L_{\mathrm{H}}}{\partial w}
= -\frac{\beta_{\mathrm{train}}}{N s_y}
\sum_n \mathrm{clip}(r_n,-\delta_h,\delta_h)
\,(X_{B_n}-X_{A_n})
+ 2\lambda w.
$$

代码中 `\delta_h=1.0`（标准化残差尺度）。

### 3.4 ACC target（负结果）

$$
y^{\mathrm{acc}} = \mathrm{ACC}_{p,A} - \mathrm{ACC}_{p,B}
= e^{\ell_{p,B}} - e^{\ell_{p,A}}.
$$

它同样“越高越难”，但尺度小（sd ≈ 0.02），且 ACC 有界。实测没有增益，见 §6。

---

## 4. 优化：active-set + 凸子问题

连续 loss 不改变阈值算子的非凸性；仍然用 E2 的 active-set loop：

1. 当前 `w`，算 `x` 和 `A`；
2. 固定 `A`，构造 `X, off`；
3. 解凸子问题：
   - BT：logistic；
   - Gaussian：加权最小二乘；
   - Huber：IRLS / L-BFGS；
4. 用真实阈值 loss 验收新 `w`；不降则回溯半步；仍不降则停；
5. 最后用 L-BFGS 在真实目标上 polish。

固定 `A` 后 `x` 是仿射的，所以 Gaussian 子问题是二次的、Huber 是凸的；**每轮子问题仍然凸**，非凸性只来自 `A` 的离散切换，和 E2 一样。

---

## 5. 数据与评测

- 数据：H4c P4 s1，core cache 13,575 train / 1,534 val / 1,362 test 图。
- 训练 pair：2,001,947 个（从 36.9M 采样），每 seed 重新采样；val 408,315 pairs；test 3,517,875 comparisons。
- 特征：冻结 a20d core 向量，512 维。
- `s`：E2 快照（`\kappa=3, \tau=10, f_{\mathrm{rest}}=0`）；mean 臂 `s=0`。
- 优化：6 outer rounds + 20 L-BFGS polish；`\lambda=10^{-3}`；`\delta=0.035`。
- 评测：rank-v1 pair / record / macro NLL；`\beta` 在 val 拟合后冻结；test 只读一次；逐玩家 l 加权 Spearman。
- 多 seed：5 seeds（0–4），每个 seed 独立采样 train pairs、独立 noteweight 初始化；每个 seed 内重新拟合 `\beta`。

---

## 6. 结果

### 6.1 Seed 0：7 臂主表

| arm | 聚合 | loss | target | val NLL | test pair | record | macro | lw | β |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| b0 | mean | BT | sign | 0.597542 | 0.576101 | 0.581431 | 0.595558 | 0.5541 | 0.988 |
| t0 | mean | Gaussian | logloss | 0.591155 | **0.568987** | 0.574399 | 0.589855 | 0.5663 | 1.937 |
| t0h | mean | Huber | logloss | 0.594081 | 0.571833 | 0.577224 | 0.591679 | 0.5623 | 1.837 |
| b2 | threshold | BT | sign | 0.588663 | 0.570055 | 0.575832 | 0.592576 | 0.5621 | 1.005 |
| t2 | threshold | Gaussian | logloss | 0.590229 | **0.565979** | **0.572283** | 0.591171 | **0.5710** | 1.522 |
| t2h | threshold | Huber | logloss | 0.590810 | 0.567602 | 0.573520 | **0.590115** | 0.5695 | 1.478 |
| t2a | threshold | Gaussian | ACC | 0.592312 | 0.570313 | 0.576845 | 0.596109 | 0.5645 | 1.716 |

B2 复现 E2：test pair **0.570055 vs 0.570041**（差 1.4e-5），val 0.588663 vs 0.588652。

配对 delta（vs b2，seed 0，test，player-cluster bootstrap 2000 次）：

| arm | pair ΔNLL | 95% CI | record Δ | macro Δ |
|---|---:|---|---:|---:|
| t2 | **−0.004076** | [−0.004709, −0.003441] | −0.003659 | −0.001532 |
| t2h | −0.002454 | [−0.002924, −0.001998] | −0.002501 | −0.002741 |
| t2a | +0.000258 | [−0.000762, +0.001310] | +0.001783 | +0.004382 |

### 6.2 5 seeds × 5 arms（HPC array）

25 个独立 1-CPU 任务；每 seed 独立采样/初始化；mean ± sd。

| arm | test pair | record | macro | lw | β | Δpair vs b2 | seeds Δ<0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| b0 | 0.576308 ± 0.000132 | 0.581615 ± 0.000123 | 0.595679 ± 0.000123 | 0.5533 | 0.991 | +0.006083 ± 0.000180 | 0/5 |
| t0 | 0.568969 ± 0.000053 | 0.574371 ± 0.000054 | 0.589834 ± 0.000104 | 0.5665 | 1.942 | −0.001256 ± 0.000229 | 5/5 |
| b2 | 0.570225 ± 0.000210 | 0.576054 ± 0.000236 | 0.592772 ± 0.000158 | 0.5618 | 1.006 | — | — |
| **t2** | **0.566205 ± 0.000185** | **0.572577 ± 0.000227** | 0.591487 ± 0.000321 | **0.5703** | 1.522 | **−0.004020 ± 0.000241** | **5/5** |
| t2h | 0.567466 ± 0.000131 | 0.573366 ± 0.000166 | **0.589906 ± 0.000198** | 0.5697 | 1.478 | −0.002759 ± 0.000236 | 5/5 |

逐 seed Δpair：

- t2：−0.003779, −0.004066, −0.004408, −0.003972, −0.003877
- t2h：−0.002702, −0.002575, −0.003172, −0.002655, −0.002693

record/macro paired delta（vs b2，5 seeds）：

- t2：record −0.003577 ± 0.000286，macro −0.001391 ± 0.000404（均 5/5 负）
- t2h：record −0.002870 ± 0.000275，macro −0.003159 ± 0.000289（均 5/5 负）
- t0：record −0.001237，macro −0.002814（均 5/5 负）

### 6.3 val 同步反向（关键 caveat）

| arm | val mean ± sd | vs b2 val |
|---|---:|---:|
| b2 | 0.588797 ± 0.000198 | — |
| t2 | 0.590328 ± 0.000368 | **+0.001531（5/5 更差）** |
| t2h | 0.591013 ± 0.000260 | +0.002216（5/5 更差） |
| t0 | 0.591138 ± 0.000183 | +0.002341（vs b2） |
| b0 | 0.597418 ± 0.000136 | +0.008621（vs b2） |

**test 增益和 val 反向都是 5/5 系统的**：不是 seed 噪声，而是 split-specific。严格按 val 选模型，t2 不会被选中。

### 6.4 同一 β 下更差

Seed 0：

| arm | own β | own-β NLL | β=1 NLL | β_b2=1.005 NLL |
|---|---:|---:|---:|---:|
| b2 | 1.005 | 0.570055 | 0.570004 | 0.570055 |
| t2 | 1.522 | **0.565979** | 0.575551 | 0.575327 |
| t2h | 1.478 | 0.567602 | 0.576162 | 0.575948 |
| t0 | 1.937 | 0.568987 | 0.586888 | 0.586618 |
| b0 | 0.988 | 0.576101 | 0.576302 | 0.576394 |

t2/t0 的增益依赖各自在 val 上重拟合的 β；在共同尺度 β=1 或 β_b2 下反而更差。官方 rank-v1 允许每 arm 在 val 上重拟合 β，所以增益“合法”，但它混合了**排序**和**尺度/校准**：
- 排序：t2 的 lw Spearman 0.5703 vs b2 0.5618（+0.0085），排序确实更好；
- 尺度：t2 的原始分数差更压缩，需要 β≈1.52 才能校准；β=1 时 NLL 更差。

---

## 7. 解读

1. **连续 logloss target 有真实信号**：t2 在 test pair/record 和 lw Spearman 上 5/5 改善；t0 在 mean 聚合上 val/test 都优于 b0。`y` 的幅度确实提供了符号之外的信息。
2. **ACC target 不行**：t2a 的 pair 点估计接近 0，record/macro 更差；logloss target 比 ACC target 好。ACC 有界、`log(1−ACC)` 更接近可加尺度，是一个合理但未证明的解释。
3. **test 增益不等于可部署提升**：val 5/5 反向，且同 β 下更差；这是 split-specific/尺度敏感，不是干净的排序-only 改进。
4. **Huber**：t2h 的 macro 最好（0.589906），pair/record 略逊 t2；val 同样反向。若更看重 macro，Huber 可选；当前不足以区分。
5. **mean 臂 t0**：唯一在 val/test 都优于 b0 的连续臂，但仍不如 b2（val +0.0023，test −0.0013）；t0 不是 b2 的替代。

---

## 8. 限制

- **单 split**：只有 H4c s1；val/test 反向可能是 split 组成差异，需要 s2/s3 或 fixed180 确认。
- **val NLL 是 in-sample β**：val 既做校准又做评测；应补 train-β 的 val 评测。
- **训练尺度固定**：`\beta_{\mathrm{train}}` 来自初始化，不参与优化；learned-β / joint calibration 未做。
- **没有局部玩家数据**：局部 `d_i` 的语义仍然只由全局标签约束；连续 loss 不解决这个问题。
- **Gaussian 假设**：`y` 可能重尾；Huber 是稳健替代，但主结果仍是 Gaussian。
- **没有 mf_dot 清洗**：玩家×谱面交互仍在 `y` 里；本轮没有做 `\Delta_{\mathrm{inter}}` residualization。

---

## 9. 复现

单 seed / 单 arm：

~~~bash
python scripts/probe_continuous_loss.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --arms b2,t2,t2h \
  --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed 0 --out-dir results/continuous_loss/s1
~~~

多 seed（HPC Slurm）：

~~~bash
sbatch scripts/slurm/h4c_continuous_loss_ms.slurm        # 25 个 1-CPU array 任务
sbatch scripts/slurm/h4c_continuous_loss_ms_eval.slurm   # afterok: per-seed metrics + 汇总
~~~

评测 / 汇总：

~~~bash
python scripts/eval_continuous_loss.py \
  --out-dir results/continuous_loss/ms/s0 \
  --split-table data/processed/step1_h4c_s1.parquet \
  --arms b0,t0,b2,t2,t2h --reference b2 --bootstrap 2000

python scripts/aggregate_continuous_loss_ms.py \
  --root results/continuous_loss/ms \
  --arms b0,t0,b2,t2,t2h --reference b2 --seeds 0,1,2,3,4
~~~

---

## 10. 产物

- 单 seed 7 臂：[results/continuous_loss/s1/](../results/continuous_loss/s1/)
- 多 seed 5×5：[results/continuous_loss/ms/](../results/continuous_loss/ms/)
  - `summary.md` / `summary.json`
  - `s0..s4/metrics.json`、`paired.json`
- 脚本：
  - [scripts/probe_continuous_loss.py](../scripts/probe_continuous_loss.py)
  - [scripts/eval_continuous_loss.py](../scripts/eval_continuous_loss.py)
  - [scripts/aggregate_continuous_loss_ms.py](../scripts/aggregate_continuous_loss_ms.py)
  - [scripts/slurm/h4c_continuous_loss_ms.slurm](../scripts/slurm/h4c_continuous_loss_ms.slurm)
  - [scripts/slurm/h4c_continuous_loss_ms_eval.slurm](../scripts/slurm/h4c_continuous_loss_ms_eval.slurm)
- 相关结果文档：[docs/continuous_loss_results.md](continuous_loss_results.md)

---

## 11. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-03 | 首版：Gaussian/Huber logloss 方法、公式、seed 0 与 5-seed 结果；记录 val 反向、同 β 更差、ACC target 负结果。 |
