# 前缀 s、ds 单头与双层 Transformer：fixed180_a995 实验方案

2026-12-03 · 设计文档（第二轮修订）· 验证 d/s 切分是否有效

> **本轮修正**
> 1. `s_i` 要看到 `i`：`z_i = U([0,i])`，不是 `[0,i-1]`；`s` 有足够信息表达 stamina/current load。
> 2. 所有主实验在 **fixed180_a995** cohort 上跑：`data/processed/step1_h4c_fixed180_a995_split.parquet`，train/val/test = 406,798 / 39,367 / 102,782 行，13,035 / 1,459 / 1,357 图，33,760 / 14,500 / 16,080 玩家。
> 3. 双层 Transformer **只完成 pretrain**；fine-tune 只针对尾部读出头，尚未完成。S/DS 用冻结的 pretrained U。
> 4. 对比两条主臂：**S = d + s（d 局部，s 前缀+当前）**、**DS = 单头 ds（前缀+当前，没有 d）**。DS 就是“无 d、尝试预测全曲”的对照，不再单列 s-only。T 作为后续基线。

## 0. 这一轮要回答什么

核心问题：**显式拆出局部 d 和前缀 s，是否比一个直接在前缀表示上预测 ds 的单头更好？**

- 如果 S 优于 DS：局部 d 的固定/局部 inductive bias 有价值；切分有效。
- 如果 DS 优于 S：切分过度约束；单头已经能从 `[0,i]` 表示里同时学到局部和前缀信息。
- 如果 T 优于两者：双层 Transformer 的整谱交互捕捉到了结构化聚合漏掉的信息。
- 如果三者接近：切分不影响 chart NLL；按可解释性/成本选。

注意：`s` 看到 `[0,i]`，所以 S 和 DS 的信息集**不再不相交**。S 的约束是“局部部分必须来自固定的 d”；DS 的约束是“所有分数来自一个前缀+当前表示上的线性头”。这是本轮实验真正比较的东西。

## 1. 数据集与基线

### 1.1 fixed180_a995

`data/processed/step1_h4c_fixed180_a995_split.parquet`

- 观测单位：账号窗口 × 谱面；强制 180 天窗口；窗口内最高 ACC 在 (90%, 99.5%]；同窗口/谱面至少 2 条存档。
- train / val / test：406,798 / 39,367 / 102,782 行。
- 图：13,035 / 1,459 / 1,357。
- 玩家：33,760 / 14,500 / 16,080。
- 评测簇：`player_id_base`；record-weighted pairs 用 [scripts/fit_core_readout.py](../../scripts/fit_core_readout.py) 的 `pair_arrays`。
- β 在 val 拟合后冻结，test 只跑一次。

### 1.2 基线 T：双层 Transformer 尾部线性头

- 设计：[2026-12-01_whole_chart_core_pooling.md](2026-12-01_whole_chart_core_pooling.md)。
- 代码：[scripts/fit_core_readout.py](../../scripts/fit_core_readout.py) 的 `--arm transformer`。
- 模型：`x_C = w^T h_bar_C + b^T g_C + v^T z_CLS`；上层 Transformer 12 层（或设计文档的 fallback）。
- 当前只完成 pretrain；15k 步 tail-head fine-tune 尚未完成。本地已有 `pretrain/best.pt`。
- T 的 fine-tuned scores 暂不作为主比较；如果需要一个即时基线，可加 **T0 = frozen pretrained U + tail linear head**（只训尾部头）。

## 2. 记号与信息集

一张谱有 K 个 core：

- `h_i`：冻结的 512 维 core 局部表示（E2 的输入）。
- `d_i = h_i^T w_d`：E2 局部头；第一版固定。
- `U`：上层 Transformer，**冻结的 pretrained 版本**（或单独标明“label-aware U”的敏感性臂）。
- `z_i = U([0,i])`：前缀+当前表示；取位置 `i` 的 hidden state。
- `s_i = w_s^T z_i`：S 的修正头。
- `ds_i = w_ds^T z_i`：DS 的单头。
- `x_C = A({r_i})`，阈值聚合：

```text
x_C = max_k (S_k - delta P_C) / W_k
r 降序，w_i = p_i c_i，W_k = sum_{j<=k} w_j，S_k = sum_{j<=k} w_j r_j，P_C = sum_i p_i
```

### 2.1 信息集

| 头 | 输入 | 输出 | 约束 |
|---|---|---|---|
| `d` | 当前 core `i`（+ 很小的局部 halo；E2 core 是 54-token 块） | 每 core 一个标量 | 局部；不看长前缀 |
| `s` | `U([0,i])` | 每 core 一个标量 | 前缀+当前；不看未来 |
| `ds` | `U([0,i])` | 每 core 一个标量 | 前缀+当前；不看未来 |
| T | 全 core 序列 + CLS | 每谱一个标量 | 整谱双向；联合模型 |

- `s` 和 `ds` 看到 `i`，所以它们可以吸收局部信息；S 的“局部性”来自固定 `d`，不是来自 `s` 的信息隔离。
- 不要再把 S 解释成“d 只看局部、s 只看历史”的完全解耦；它是“固定局部项 + 前缀+当前修正项”。
- 这点必须写进结论：如果 S 优于 DS，说明固定局部项有 inductive bias；如果 DS 优于 S，说明 `s` 的信息隔离/固定 d 是约束。

### 2.2 关于 `mu`

- `mu` 不参与联合训练；最多在最终 S/DS/T 冻结后做 post-hoc 残差探针。
- 如果 `mu` 提点，说明主模型还有未捕捉的图级信息，作为 limitation；不要把它加入主表。
- 本轮不把 `mu` 作为主实验臂。

## 3. 主实验 S：d + s

### 3.1 模型与目标

```text
d_i = h_i^T w_d                 # 固定（E2 on fixed180_a995）
z_i = U([0,i])                  # 冻结 pretrained U
s_i = w_s^T z_i                 # 512d 线性头
r_i = d_i + s_i
x_C = A(r)
L(w_s) = BT(x) + lambda_s * ||w_s||^2
```

- 只优化 `w_s`（512 维）；`d` 和 `U` 固定。
- 初始化：`w_s=0`，或用 E2 手写 `s` 在 `z_i` 上最小二乘蒸馏。
- `s` 不 clip；保留无约束线性头。若饱和严重，只作为诊断报告，不在主方案里改。

### 3.2 Active-set 凸子问题

固定活跃集 `A_C = {i: p_i>0, r_i > x_C}`：

```text
x_C = offset_C + X_C^T w_s
offset_C = (sum_{i in A_C} p_i d_i - delta P_C) / sum_{i in A_C} p_i
X_C     = (sum_{i in A_C} p_i z_i) / sum_{i in A_C} p_i
```

用 [probe_threshold_pool.py](../../scripts/probe_threshold_pool.py) 的 `fit_logistic` 解凸子问题，再重算活跃集、精确 NLL 验收、回溯、L-BFGS polish。与 [probe_history_core.py](../../scripts/probe_history_core.py) 的 `fit_arm` 同构，只是特征从 `h_i` 换成 `z_i`，固定的是 `d` 而不是 `s`。

### 3.3 诊断

- S vs d-only vs DS 的 val/test NLL；
- `s` 与 `d` 的图内相关：如果很高，`s` 在吸收局部难度；
- `s` 的图内/图间方差、`s_mean` vs star、饱和；
- shuffle：打乱前缀 core 顺序，重算 `z_i`；如果 NLL 增益消失，说明依赖顺序；
- reset：谱首 `s=0`；
- prefix swap：同 local 不同长前缀；`s` 应变、`d` 不变。

## 4. 主实验 DS：单头 ds

### 4.1 模型与目标

```text
z_i = U([0,i])                  # 同一个冻结 U
ds_i = w_ds^T z_i               # 512d 线性头；没有显式 d
x_C = A(ds)
L(w_ds) = BT(x) + lambda_ds * ||w_ds||^2
```

- 初始化：`w_ds=0`，或用 S 的 `d + s` 在 `z_i` 上蒸馏（`min ||w_ds^T z_i - (d_i+s_i)||^2`）。
- Active-set 子问题与 S 相同，但 `offset_C = -delta P_C / sum_{A_C} p_i`，`X_C = sum_{A_C} p_i z_i / sum_{A_C} p_i`，没有固定 `d`。

### 4.2 诊断

- DS vs S vs T；
- DS 的分数与 `d`、`s` 的相关：DS 是否学出了类似 `d+s` 的结构；
- DS 的图内/图间方差、饱和、active mass；
- 如果把 DS 的 `w_ds` 投影到 `z` 的局部/前缀子空间，是否能分解出类似 `d` 和 `s` 的方向（可选诊断）。

## 5. 基线 T：双层 Transformer 尾部线性头

- `x_C = w^T h_bar_C + b^T g_C + v^T z_CLS`；
- 当前只有 pretrained U；tail-head fine-tune 尚未完成，T 的正式分数暂缺。
- 与 S/DS 用**同一 cohort、同一 pair 集、同一 β 协议**。
- 可选的即时基线 **T0**：frozen pretrained U + tail linear head（只训尾部头），用来给 S/DS 一个同 U 的对照。
- T 是整谱联合模型，能看到全部 core 和交互；S/DS 是结构化/线性读出。
- 如果 T 明显更好，说明结构化聚合漏掉了整谱交互；如果 S/DS 接近 T，说明结构化读出已经足够。

## 6. 公平性要求

这是本轮最重要的实验设计细节：

1. **同一个 U**：S 和 DS 用**冻结的 pretrained U**（`pretrain/best.pt`，masked-core reconstruction）。T 当前也只有 pretrained U；等 T 的 tail-head fine-tune 完成后，如果要用它的 U，必须单列 S-ft/DS-ft 并标 label-aware。
2. **同一个 d**：S 的 `d` 必须在 fixed180_a995 上训练/校准，不能直接用旧 s1 的 E2。`h4c_fixed180_e2.slurm` 正在新 cohort 上跑 E0/E2；用它的 `w_e2`。
3. **同一个 pair 集**：S/DS/T 用同一 `pair_arrays`、同一 record 权重、同一 `player_id_base` 簇；test 只跑一次。
4. **同一个 β 协议**：val 拟合 β，test 冻结；pair/record/macro 三口径。
5. **同一个 core cache / 图交集**：先确定 S/DS/T 都有分数的共同图集；不允许各臂各自跳过缺图。
6. **U 的 label-aware 敏感性臂单独标**：如果要用 T 的 fine-tuned U 跑 S/DS，必须标成 `S-ft`/`DS-ft`，不能和主 S/DS 混排。

## 7. 对照与实验矩阵

| 臂 | d | s / ds 输入 | 读出 | 目的 |
|---|---|---|---|---|
| D-only | E2 固定 | 无 | `A(d)` | 局部基线 |
| **S** | E2 固定 | `U([0,i])` | `A(d+s)` | 主实验 1：显式切分 |
| **DS** | 无 | `U([0,i])` | `A(ds)` | 主实验 2：无 d 单头（就是“无 d 预测全曲”的对照） |
| T0 | 无 | frozen U + CLS | 尾部线性头 | 即时基线：只训尾头 |
| T | 无 | 全序列 + CLS | 尾部线性头 | 后续基线：tail-head fine-tune 完成后 |
| S-ft | E2 固定 | T 的 fine-tuned U | `A(d+s)` | 敏感性：label-aware U（后续） |
| DS-ft | 无 | T 的 fine-tuned U | `A(ds)` | 敏感性：label-aware U（后续） |
| T+μ | 无 | 全序列 + CLS | 尾部头 + post-hoc μ | 诊断：剩余图级信息 |

### 主要比较

1. **S vs DS**：固定局部 d 是否提供额外信息；切分是否有效。
2. **S vs T0/T**：结构化切分是否接近/超过同 U 的尾头/整谱 Transformer。
3. **DS vs T0/T**：无 d 单头是否接近尾头/整谱 Transformer。
4. **S vs d-only**：前缀修正 s 是否提供额外信息。
5. **DS vs d-only**：无 d 单头是否超过局部基线。

### 诊断指标

- chart NLL：pair / record / macro；
- 逐玩家 l 加权 Spearman；
- `s` 与 `d` 的图内相关、`s` 的图内/图间方差、饱和；
- DS vs `d+s` 的分数相关；
- shuffle/reset/prefix-swap；
- 覆盖率、长谱分组、两半一致性。

## 8. 预期与解释

| 结果 | 解释 |
|---|---|
| S < DS（NLL 更低） | 固定局部 d + 前缀修正 s 的 inductive bias 有效；切分值得保留 |
| DS < S | 切分过度约束；单头从 `[0,i]` 表示里同时学局部+前缀更好 |
| T < 两者 | 整谱 Transformer 捕捉到结构化聚合漏掉的交互 |
| S ≈ DS | 固定 d 没有增量；单头已经足够 |
| DS ≈ d-only | 前缀表示没有提供超出局部 d 的信息 |
| S ≈ d-only | 前缀修正 s 没有提供额外信息 |

注意：`s` 看到 `[0,i]`，所以 S 和 DS 的信息集重叠；S 的优势只能来自“固定局部 d 的 inductive bias”，不能来自“s 看不到 i”的信息隔离。

## 9. 待确认问题

1. **T0 现在跑吗？** T 只有 pretrain；要不要先跑一个 frozen U + tail linear head（只训尾头）的 T0，作为同 U 的即时基线？还是等 T 的 tail-head fine-tune 完成？
2. **fixed180 E2 的 `d` 还在跑，不急着等。** 先跑 DS（不需要 d）和 T0（frozen U + tail head）；S 等 `w_e2` 产出后再跑。不要用旧 s1 的 `d` 代替。
3. **`pretrain/best.pt` 的预训练图集是否排除了 fixed180 test 图？** 需要确认没有 test 泄漏；如果预训练见过 test 图，S/DS/T 都会偏乐观。
4. **pair 口径**：fixed180 的 record-weighted pairs 用 `fit_core_readout.py` 的 `pair_arrays`；T0/T 的评测必须用同一套 pair hash/权重。
5. **长谱分段**：E2 的 `d` 不按 1024 分段；S/DS 的 `z_i` 受 pretrained U 限制，必须按 pretraining 的 1024-core 分段。这样 `z_i` 在段边界会 reset（丢失上一段上下文）。接受这个边界损失，还是对长谱加 overlap/滑窗？我建议先接受，并在长谱子组单独报告。
6. **`s` 不 clip 已确认**；保留无约束线性头。

## 10. 实现与产物

### 10.1 需要的新代码

1. **causal CoreReadout**：当前 [dcr/core_readout.py](../../dcr/core_readout.py) 的 `TransformerStack` 只支持 key_padding_mask；需要加 `src_mask` / `is_causal`，让 `z_i = U([0,i])`。
2. **前缀表示缓存**：`scripts/extract_prefix_states.py`，输出 `z_i`（512d fp16）+ index；按 `[0,i]` 取位置 `i`。
3. **S/DS 拟合**：`scripts/probe_stamina_prefix.py`，复用 `fit_logistic`、`exact_eval`、`score_arm`；支持 `--mode {s,ds}`。
4. **评测**：`scripts/eval_core_scores.py` 或 `fit_core_readout.py` 的 `pair_arrays`/`fit_beta`/`metrics`；统一 pair 集。
5. **T 基线**：`scripts/fit_core_readout.py --arm transformer`；当前只有 pretrain，tail-head fine-tune 完成后才有正式 T。可先跑 T0（frozen U + tail head）作即时基线。

### 10.2 产物

- `data/processed/h4c_a20d_prefix_states/{train,val,test}/`：`z_i` 缓存。
- `results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/prefix/`：S/DS 的 `w_s`/`w_ds`、scores、metrics、paired delta。
- `results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/finetune_transformer/`：T 的 checkpoint/scores。
- 统一比较表：S、DS、d-only、T0、T、S-ft、DS-ft、T+μ。

### 10.3 HPC 顺序

1. 确认 fixed180 core cache 覆盖 train/val/test 图集。
2. 加载 pretrained U，加 causal mask，抽 `z_i`（train/val/test）。
3. **先跑 DS**：拟合 `w_ds`；它不需要 E2，可以和 E2 并行。
4. **再跑 T0**：frozen U + tail head，只训尾头；它也不需要 E2。
5. **S 等 E2**：`w_e2` 产出后，固定 `d`，拟合 `w_s`；不要用旧 s1 的 d。
6. 跑 d-only 诊断（用 fixed180 E2）；DS 就是无 d 的对照，不再单列 s-only。
7. T 等 tail-head fine-tune 完成后再补；配对 bootstrap；test 只跑一次。

### 10.4 执行状态（2026-12-03 11:20）

- 正确 HPC 账号是 `dsaa2012_065@hpc2login.hpc.hkust-gz.edu.cn`；CPU 队列为空，但首次提交的 14292026/14292027 处于 Priority/Dependency，尚未开跑，已取消。
- 改用云服务器（192 物理核，容器 `nproc=64`，1 TB RAM）；core cache + pretrain checkpoint 已同步。
- `scripts/run_cpu_pipeline_alt.sh` 于 **2026-12-03 11:33:30** 启动，PID 6025；**2026-12-03 13:31:32 完成**。
- 首轮结果见 **[docs/fixed180_stamina_s_ds_results.md](../fixed180_stamina_s_ds_results.md)**：S test record/pair 0.55696/0.55585，DS 0.55884/0.55786，E2 0.55905/0.55844，T0 0.67094；S−DS pair −0.00203（CI [−0.00333, −0.00067]），S−E2 pair −0.00263（CI [−0.00429, −0.00105]）。shuffle 控制：S_orig 0.55585 → S_shuffle 0.59642 → d_only 0.59879。

## 11. 风险

1. **`s` 看到 `i`，S 和 DS 的信息集重叠**；S 的优势只能来自固定 d 的 inductive bias，不能解释成“信息隔离”。
2. **U 的 label-aware 泄漏**：主实验必须用冻结 pretrained U；T 目前只有 pretrain，等它 fine-tune 后不要混用。
3. **d 的 cohort 不匹配**：旧 s1 的 d 不能直接用于 fixed180；必须等 fixed180 E2。E2 还在跑，S 不要提前启动。
4. **S/DS 的线性头可能不够强**：512 维线性头 + 阈值聚合；如果 DS 明显弱于 T，先检查 `z_i` 的 causal 对齐、特征尺度、β。
5. **chart NLL 增量可能很小**：同头 2×2 里 `thr_r` 比 `mean_d` 只低 0.0038；S/DS/T 的差异可能在千分之几，需要配对 CI。
6. **长谱分段**：S/DS/T 的分段规则必须一致；否则 coverage 和分数不可比。

---

## 12. 相关文档与代码

- 双重 Transformer 设计：[2026-12-01_whole_chart_core_pooling.md](2026-12-01_whole_chart_core_pooling.md)
- 局部难度 + stamina 设计：[2026-11-30_local_difficulty_stamina_design.md](2026-11-30_local_difficulty_stamina_design.md)
- 压缩历史可识别性：[2026-12-01_compressed_history_identifiability.md](2026-12-01_compressed_history_identifiability.md)
- 局部难度锚定方案：[2026-12-02_local_difficulty_anchor_plan.md](2026-12-02_local_difficulty_anchor_plan.md)
- 诊断报告：[local_difficulty_diagnostics.md](../local_difficulty_diagnostics.md)
- 阈值算子：[dcr/threshold_pool.py](../../dcr/threshold_pool.py)
- 历史探针：[scripts/probe_history_core.py](../../scripts/probe_history_core.py)
- 阈值拟合：[scripts/probe_threshold_pool.py](../../scripts/probe_threshold_pool.py)
- Core readout：[dcr/core_readout.py](../../dcr/core_readout.py)
- Core readout fine-tune：[scripts/fit_core_readout.py](../../scripts/fit_core_readout.py)
- 预训练：[scripts/pretrain_core_readout.py](../../scripts/pretrain_core_readout.py)
- fixed180 E2：[scripts/slurm/h4c_fixed180_e2.slurm](../../scripts/slurm/h4c_fixed180_e2.slurm)

---

## 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-03 | 首版：固定 d 拟合线性 s；active-set 凸子问题；d/s 交替；上层 Transformer 的 prefix/global/joint 三种角色。 |
| 2026-12-03 | 第二轮：s 改为看 [0,i]；切换到 fixed180_a995；加入 DS 单头与 T 尾头两条主臂；补充公平性要求、s-only 诊断、待确认问题。 |
| 2026-12-03 | 第三轮：T 只有 pretrain；DS 就是无 d 对照（删除 s-only）；s 不 clip；E2 不分 1024 段，S/DS 的 z_i 按预训练分段；补 T0 即时基线。 |
