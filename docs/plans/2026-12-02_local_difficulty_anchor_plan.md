# 局部难度 + 历史修正：保留 `d+s` 语义的锚定方案

2026-12-02 · 设计文档 · 取代 2026-12-02 讨论中的硬 `μ/e` 分解

## 0. 一句话

**保留现有的 `d_i`（局部难度）+ `s_i`（历史修正）+ `A(d+s)` 聚合器不动；给 `d` 加局部锚，给 `s` 加历史锚，图级 BT 只负责校准组合。**
`μ/e` 只作为 `d` 的图级/图内分解用于诊断和可选的软正则，不作为独立模型、不进入聚合器、不替代 `d`。

这样既保留 aggregate 的局部难度语义，又避免“先训一个弱 μ 再用 e 补”的 underfit 风险。

---

## 1. 问题：全局标签只能监督一个复合量

设一张谱有 K 个局部单元（token 或 core），`d_i` 是局部难度，`s_i` 是历史修正，`p_i` 是判定质量。图级分数是

$$
x_C = A\big(\{d_i + s_i\}\big),
$$

其中 `A` 是阈值聚合（[threshold_pool](../../dcr/threshold_pool.py)）或判定数加权均值。训练标签只有同玩家谱对的胜负，BT loss 只通过 `x_C` 依赖 `d` 和 `s`：

$$
\mathcal L = \operatorname{BCE}\big(\beta(x_B - x_A), y\big).
$$

一个标量监督两个块，必然欠定：

- 两个块都自由、都看同样输入时，`d_i + a, s_i - a` 给出同一个 `x_C`，loss 不变；
- 全局 BT 只看 `x_B - x_A`，连“所有谱加同一个常数”都不识别；
- 阈值聚合只给活跃段梯度，且 `\partial x/\partial d_i = p_i c_i / Z` 与 `d_i` 无关，只约束活跃集的加权和与成员。

所以“两个头 + 一个全局 loss”会混淆，不是实现 bug，是可识别性问题。详见 [2026-12-01_compressed_history_identifiability.md](2026-12-01_compressed_history_identifiability.md) 与 [2026-11-29_accuracy_threshold_pooling.md](2026-11-29_accuracy_threshold_pooling.md) 的“局部难度与斜率的识别”。

### 1.1 上一版硬 `μ/e` 分解为什么收回

上一版提出

$$
x_C = A(\mu_C + e_i + s_i),\qquad \sum_i p_i e_i = 0,
$$

并建议先训 `μ-only`，再联合 `e` 微调。这个方案有两个问题：

1. **μ-only 不是强基线。** 纯全局模型缺少局部/尾部结构；真正提升图级 NLL 的是 `d` 的局部结构和 `s` 的历史结构，不是 μ 本身。
2. **`e` 一旦成为独立残差，就不再是局部难度。** `A` 的语义是“局部难度 + 历史修正的阈值失分”；如果 `A` 作用在 `e` 上，它只是对任意残差做池化，语义丢失。
3. **硬零均值 + 弱 μ 会 underfit。** 如果 μ 预测不准，零均值 `e` 又补不回图级水平，最终模型可能比原来的 `d+s` 更差。

因此本方案把 `μ/e` 降级为**诊断分解**，语义对象保持为 `d`。

---

## 2. 数据依据：E2 的局部与历史信号

完整诊断见 [local_difficulty_diagnostics.md](../local_difficulty_diagnostics.md)，数值在 [results/d2v_e1_e3/h4c/a20d/local_diag/](../../results/d2v_e1_e3/h4c/a20d/local_diag/)。

### 2.1 口径对齐

| 口径 | 样本/粒度 | d vs 瞬时 Sunny |
|---|---|---:|
| docs §8 pilot | 30 图、token 级、pooled | +0.133 |
| 同 30 图、core 级、pooled | 30 图、0.6 s core | +0.132 |
| 全 test、core 级、pooled | 1200 图 | +0.598 |
| 全 test、core 级、within-chart | 1200 图 | **+0.387**（91% 图为正） |
| 全 test、core 级、within-chart detrended | 1200 图 | **+0.367**（91% 图为正） |

30 图 pilot 的低相关主要是样本：那 30 张图 star 均值 4.22 / sd 0.92，全量 5.22 / sd 1.42；mean d 均值 −1.71 / sd 0.54，全量 −0.85 / sd 1.13。**不能拿 30 图 pilot 推断全 test，也不能说 `d` 只会预测全局。**

### 2.2 `d` 与 `s` 的分工

| 变量 | 对瞬时 Sunny（detrended） | 对前缀 mean/star（detrended） |
|---|---:|---:|
| `d` | **+0.367** | +0.064 / +0.034 |
| `s` | −0.157 | **+0.228 / +0.247** |

- `d` 携带**局部内容难度**，几乎不携带前缀历史；
- `s` 携带**前缀历史**，与瞬时难度负相关（符合 `s = clip(F − d)` 的 gap 形式）；
- 方差分解（judgement-weighted）：`d` 图间 51.3% / 图内 48.7%；`s` 图间 6.9% / 图内 93.1%。

### 2.3 同头 2×2：图级收益来自 `s` + 阈值，不是 `d` 的尾部

同一 E2 头、同一 3,517,875 个 test pair（[score_comparison.json](../../results/d2v_e1_e3/h4c/a20d/local_diag/score_comparison.json)）：

| 分数 | mean | threshold |
|---|---:|---:|
| `d` | **0.573836** | 0.595551 |
| `d+s` | 0.579912 | **0.569723** |

配对 delta（player-cluster bootstrap 2000 次）：

| 对比 | ΔNLL | 95% CI |
|---|---:|---|
| `thr_d − mean_d` | +0.021716 | [+0.019589, +0.023940] |
| `mean_r − mean_d` | +0.004662 | [+0.003471, +0.005777] |
| `thr_r − thr_d` | −0.040417 | [−0.042606, −0.038197] |
| `thr_r − mean_r` | −0.009947 | [−0.011074, −0.008822] |
| `thr_r − mean_d` | −0.003795 | [−0.004734, −0.002836] |

读法：

- `mean_d` 是**同一个 d 的图级均值**，不弱；它比 `thr_d` 和 `mean_r` 都好。
- `thr_d` 比 `mean_d` 差 0.0217：这个头的 `d` 尾部单独用不是好的图级分数。
- `thr_r` 比 `thr_d` 好 0.0404：`s` 是让阈值有用的关键。
- `thr_r` 比 `mean_d` 好 0.0038：`d+s` 结构对图级 NLL 的真实增量是**千分之几**，不是从很弱的基线拉到很强。
- 因此：局部锚定的主要价值是**局部语义/可解释性**，chart NLL 是附加收益；不要期待它自动带来大幅提升。

### 2.4 E2 的两个块都没有被单独监督好

- `d` 用全局 BT 训出来，局部相关 +0.37 是“副产品”，不是局部 teacher 监督的结果。
- `s` 是手写 gap 算子，`s_mean = 2.55/κ=3`、`s_sat_frac = 47%`、活跃物量 9.5%→12.7%；历史顺序有用（E2 vs E2-shuffle −0.00745），但映射很粗。
- 两个块的语义都还不够干净，这正是本方案要加锚的地方。

---

## 3. 修正方案：`d` 是语义对象，`A(d+s)` 不变

### 3.1 模型

$$
d_i = w^\top h_i,\qquad s_i = \operatorname{history}(\text{prefix}_i),\qquad
x_C = A\big(\{d_i + s_i\}\big).
$$

- `d_i` 仍是局部难度；
- `s_i` 仍是历史修正；
- `A` 仍是原来的阈值聚合或判定数加权均值；
- 不引入独立的 `μ` 头，不强制 `d = μ + e`，不把 `e` 当第二语义。

### 3.2 损失

$$
\mathcal L =
\underbrace{\operatorname{BT}(x_C)}_{\text{图级主目标}}
+ \lambda_l \underbrace{\mathcal L_{\text{local}}(d_i, t_i)}_{\text{局部锚}}
+ \lambda_h \underbrace{\mathcal L_{\text{hist}}(s_i, s_i^T)}_{\text{历史锚}}.
$$

- `BT(x_C)` 仍是主损失，负责图级 NLL；
- `L_local` 直接锚定 `d_i`，不是锚定 `e_i`；
- `L_hist` 锚定 `s_i`，防止它变成全局偏移；
- 局部/历史锚是正则项，不替代主目标。

### 3.3 `μ/e` 只做诊断

$$
\mu_C = \frac{\sum_i p_i d_i}{\sum_i p_i},\qquad e_i = d_i - \mu_C.
$$

- 这两个量只用于检查：`d` 的 between/within 方差、`e` 是否和 star 相关、`e` 是否和局部 teacher 相关、`μ` 是否等于图级均值。
- 如果 μ 只是一个精确的图级均值，`\sum_i p_i e_i` 恒为 0，不需要正则；只有当你把 μ 换成一个容量受限的预测头时，才加 `\lambda_c (\sum_i p_i e_i)^2` 的软正则（`\lambda_c` 很小），且**不做硬零均值**，避免弱 μ 导致 underfit。
- `A` 的输入始终是 `d+s`，不是 `e`；语义不丢。

---

## 4. 分阶段训练日程

### Stage 0：BT-only 基线

$$
\mathcal L = \operatorname{BT}\big(A(d+s)\big).
$$

这是当前 E2 的配置。记录 test pair/record/macro NLL、局部保真度、`s` 的饱和比例。

### Stage 1：加局部锚

$$
\mathcal L = \operatorname{BT}\big(A(d+s)\big) + \lambda_l \mathcal L_{\text{local}}(d, t).
$$

- 从小的 `λ_l` 开始（如 0.01），在 val 上扫 0.003/0.01/0.03/0.1；
- 同时看 chart NLL 和局部保真度（`d` vs 瞬时 Sunny 的 within/detrended）；
- 如果 chart NLL 变差超过预先设定的容许差（建议 +0.001 pair NLL），减小 `λ_l` 或只在诊断里用。

### Stage 2：加历史锚

$$
\mathcal L = \operatorname{BT}\big(A(d+s)\big) + \lambda_l \mathcal L_{\text{local}} + \lambda_h \mathcal L_{\text{hist}}(s, s^T).
$$

- `s^T` 可以是 E2 快照、固定衰减负荷（5/20/60 s）或学习 memory 的重建目标；
- 加 reset、shuffle、prefix-swap 对照；
- 检查 `s` 的图内方差、饱和比例、active mass。

### Stage 3：联合微调（可选）

- `d` 和 `s` 都用小学习率联合微调，锚继续开；
- 目的不是再提 chart NLL，而是让两个块的尺度/组合更协调；
- 如果 Stage 1/2 没有稳定收益，不建议直接进 Stage 3。

---

## 5. 局部锚与历史锚的具体实现

### 5.1 局部锚

**A. Sunny 原始 `DAll`**

- 用原始序列，不是 3.2 s 平滑的公共图线，也不是整曲 star；
- 按 core 的判定质量加权对齐到 0.6 s core；
- 每张谱内中心化：`t_i ← t_i − mean_p(t)`；
- `L_local = Huber(d_i, t_i)` 或图内 ranking。

**B. MinaCalc 区间分**

- 用 [minacalc](../../minacalc/) 的逐区间打分，对齐到同一 core 网格；
- 同样中心化后做 Huber/ranking；
- 优点：可复现、无需 JS；缺点：和玩家行为有 domain gap。

**C. 图内 ranking**

$$
\mathcal L_{\text{local}} = -\log \sigma(d_i - d_j),\qquad t_i > t_j.
$$

- 只使用 teacher 的排序，不使用尺度；
- 对 teacher 的 scale mismatch 更稳；
- 适合作为第一版，因为不需要校准 teacher 的绝对尺度。

**注意事项**

- 锚 `d_i`，不是锚 `e_i`；`d` 的图级水平仍由 BT 校准。
- 不要用整曲 star 当局部 teacher；它是全局标签，会把 `d` 拉回全局。
- 不要把 teacher 的绝对水平直接加到 `d` 上；只锚局部形状/排序。
- teacher 不是 ground truth；报告它的局限，不要把它当因果标签。

### 5.2 历史锚

**A. 固定前缀状态**

- 5/20/60 s 衰减负荷，按实际时间间隔更新；
- 在固定时间边界读取，强制新谱 reset；
- 只使用经过前缀依赖检查的递推量，禁用整谱长度修正或未来输入。

**B. E2 快照**

- 用当前 `s` 的 E2 版本作为锚；
- 加 shuffle/reset 对照；
- 注意 E2 的饱和：`s_mean=2.55/κ=3`、`s_sat_frac=47%`；可以考虑更小的 κ 或 rate 形式。

**C. 学习 memory**

- 小 GRU / 2–4 个 memory token，按时间接收负荷块；
- 目标是重建固定前缀状态；
- 冻结 memory，只拟合 `λ`；
- 参考 [2026-12-01_compressed_history_identifiability.md](2026-12-01_compressed_history_identifiability.md)。

**注意事项**

- `s` 只读前缀，不读当前/未来 core；
- 加 reset（谱首 s=0）、shuffle（打乱负荷顺序）、prefix swap（同 local 不同前缀）；
- 如果 `s` 和 star 高度相关，说明它在偷全局；检查图内方差和 prefix 相关。

---

## 6. 与之前方案的区别

| | 上一版硬 `μ/e` | 本方案：锚定 `d+s` | 你的交替方案 |
|---|---|---|---|
| 语义对象 | `μ`、`e` 各自有角色 | **`d` 是唯一语义对象** | `d`、`s` 两个块 |
| `A` 的输入 | `A(μ+e+s)` | **`A(d+s)`，原封不动** | `A(d+s)` |
| `μ-only` | 先训 μ，再 joint | **只做控制/诊断** | 可作为固定块 |
| `e` | 独立零均值头 | **只做 `d` 的图内分解/诊断** | 不引入 |
| 局部监督 | 锚 `e` | **锚 `d`** | 取决于实现 |
| 历史监督 | 锚 `s` | **锚 `s`** | 取决于实现 |
| 性能来源 | 不明确 | **`d` 的局部结构 + `s` 的历史结构 + BT 校准** | `d+s` + 交替优化 |
| 风险 | 弱 μ + 硬零均值 → underfit；`e` 失去语义 | 局部 teacher 不准 → 局部语义偏差；chart NLL 可能不涨 | 固定块无锚 → 交替振荡 |

**关系**：

- 你的交替方案可以作为本方案的**训练日程**：固定 `d` 时拟合 `s`，固定 `s` 时拟合 `d`；
- 但每一步的固定块要有锚（局部 teacher / 前缀状态），否则交替只是把两个头的混淆拉长成多轮振荡；
- 本方案不反对交替，反对的是“固定一个无锚的块，然后用全局 loss 拟合另一个块”。

### 6.1 双层 Transformer 放哪里

代码骨架在 [dcr/core_readout.py](../../dcr/core_readout.py) 和 [scripts/pretrain_core_readout.py](../../scripts/pretrain_core_readout.py)，实验还没跑；计划见 [2026-12-01_whole_chart_core_pooling.md](2026-12-01_whole_chart_core_pooling.md)。

| 角色 | 输入 | 输出 | 约束 |
|---|---|---|---|
| `μ` 全局修正 | 图级/前缀池化 | 每谱一个标量 | 不看局部序列；容量受限 |
| `s` 前缀修正 | 前缀 core 序列（causal） | 每 core 一个标量 | 不看当前/未来；bottleneck；锚定前缀状态 |
| 局部 `d` | 当前 core + halo | 每 core 一个标量 | local-only；局部锚 |
| 整谱 readout | 全 core 序列 | 每谱一个标量 | 这是 joint model，不是 `μ/s` 分离；必须做 local fidelity 诊断 |

- 如果 Transformer 看全 core 序列，它就能编码局部信息；你“固定局部再拟合 Transformer”，它会学会修正局部误差，下一轮局部就没有残差。这不是分离，只是换了一个更大的联合模型。
- 如果它做 `μ`，输入限制为图级/前缀摘要，输出一个标量；
- 如果它做 `s`，用 causal/prefix-only 输入，输出每 core 修正；
- 不要用一个无约束 Transformer 同时做 `μ` 和 `s`。

---

## 7. 实验矩阵与验收

### 7.1 臂

| 臂 | 局部锚 | 历史锚 | 目的 |
|---|---|---|---|
| E0 | 无 | 无 | 当前 `d+s` BT 基线 |
| E1 | Sunny DAll | 无 | 局部锚是否改善局部保真度、是否伤 chart NLL |
| E2 | MinaCalc 区间 | 无 | teacher 敏感性 |
| E3 | 图内 ranking | 无 | 不用 teacher 尺度的局部锚 |
| E4 | 无 | 固定前缀状态 | 历史锚是否改善 `s` |
| E5 | 最优局部锚 | 最优历史锚 | 两个锚是否叠加 |
| E6 | 无 | 无 | 双层 Transformer 作为 `μ` 或前缀 `s`（后续） |

### 7.2 对照

- **global-only**：`mean_d`、`thr_d`、`mean_r`、`thr_r` 四格；
- **shuffle**：打乱历史负荷顺序，保留负荷分布；
- **reset**：谱首 s=0；
- **prefix swap**：同 local 不同长前缀；
- **position counterfactual**：同一判定在窗首/窗中/窗尾；
- **local fidelity**：`d` vs 瞬时 Sunny 的 within/detrended；
- **variance decomposition**：`d`、`s`、`r` 的 between/within；
- **active mass / saturation**：阈值活跃判定占比、`s` 饱和比例。

### 7.3 指标

- chart NLL：pair / record / macro，β 在 val 拟合后冻结；
- 逐玩家 l 加权 Spearman；
- 局部保真度：within-chart 与 detrended 相关；
- `s` 的前缀相关、图内方差、reset/shuffle 恢复；
- 覆盖率与长谱分组。

### 7.4 验收

- 局部锚：chart NLL 不劣于 E0 超过 +0.001 pair NLL，同时局部保真度提升；如果为了语义可以接受小幅 chart NLL 损失，但要在文档里写明。
- 历史锚：chart NLL 改善或至少不劣，且 shuffle 对照消失/减弱。
- 两个锚叠加：至少不低于单独最优；如果互相抵消，先查 `s` 的饱和和 `d` 的尺度。
- 如果局部锚让 chart NLL 明显变差，说明 teacher 与 chart 目标不一致；减小 `λ_l`，或把局部锚只用于诊断。

---

## 8. 风险与不能说的话

1. **teacher 不是 ground truth。** Sunny DAll / MinaCalc 是算法局部曲线，不是玩家逐段表现；局部锚可能把 `d` 拉向算法偏好。
2. **局部锚不保证 chart NLL 提升。** 数据已经显示 `thr_d` 比 `mean_d` 差；`d` 的图内变化对图级排序的增量有限。局部锚的主要价值是语义/可解释性。
3. **历史锚可能过约束。** E2 的 `s` 已经饱和；如果锚太强，`s` 可能失去灵活性。先小 `λ_h`，看 val。
4. **不能把 score-level NLL 差异外推成玩家局部表现或因果机制。**
5. **不能再用 30 图 pilot 推断全 test。** 30 图是最容易、最同质的子集；全量 core 级 `d` vs 瞬时 Sunny 是 +0.37。
6. **双层 Transformer 还没跑。** 它是容量更大的联合模型，不是自动的 `μ/s` 分离器；输入限制是关键。
7. **aggregate 的语义依赖 `d` 是局部难度。** 如果局部锚把 `d` 拉成别的量，`A` 的语义仍然可疑；要同时报告局部保真度。

---

## 9. 下一步

1. **先做 Stage 0/1 的最小对照**：在现有 `probe_history_core.py` 的 `d+s` 上，加一个 `--local-anchor`（Sunny DAll 或图内 ranking），`λ_l` 扫 0.003/0.01/0.03，val 选，test 一次。
2. **同时报告局部保真度和 chart NLL**；如果 chart NLL 不涨但局部保真度涨，明确写“这是语义收益，不是排序收益”。
3. **再做 Stage 2**：加固定前缀状态锚，比较 E0/E4/E5；检查 `s` 的饱和、图内方差、shuffle。
4. **HPC 诊断**（来自 [local_difficulty_diagnostics.md](../local_difficulty_diagnostics.md) §6.3）：
   - 导出 E0/E2 mean val/test 分数表；
   - token cache 上算 token 级 within/detrended；
   - 跑 `prefix_swap_counterfactual.py --mode core`。
5. **最后再考虑双层 Transformer**：先把它当 `μ`（图级输入）或前缀 `s`（causal 输入）的候选，不要直接替代 `d`。

---

## 10. 产物与相关文档

- 诊断报告：[docs/local_difficulty_diagnostics.md](../local_difficulty_diagnostics.md)
- 诊断数据：[results/d2v_e1_e3/h4c/a20d/local_diag/](../../results/d2v_e1_e3/h4c/a20d/local_diag/)
- 阈值聚合：[dcr/threshold_pool.py](../../dcr/threshold_pool.py)
- 历史探针：[scripts/probe_history_core.py](../../scripts/probe_history_core.py)
- 前缀反事实：[scripts/prefix_swap_counterfactual.py](../../scripts/prefix_swap_counterfactual.py)
- 局部难度 + stamina 设计：[2026-11-30_local_difficulty_stamina_design.md](2026-11-30_local_difficulty_stamina_design.md)
- 压缩历史可识别性：[2026-12-01_compressed_history_identifiability.md](2026-12-01_compressed_history_identifiability.md)
- 整谱 core readout：[2026-12-01_whole_chart_core_pooling.md](2026-12-01_whole_chart_core_pooling.md)
- 达标聚合设计：[2026-11-29_accuracy_threshold_pooling.md](2026-11-29_accuracy_threshold_pooling.md)

---

## 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-02 | 首版：保留 `d+s` 与 `A`，局部锚 `d`、历史锚 `s`；`μ/e` 降级为诊断/软正则；收回上一版硬 `μ/e` 分解。 |
