# fixed180_a995：S（d+s）vs DS（单头 ds）vs E2 vs T0

2026-12-03 · 首轮 CPU 结果 · 云服务器 192 核 / 64 线程

> **一句话**：在 fixed180_a995 上，**S = 固定局部 d + 前缀/当前 s** 显著优于 DS（单头 ds）和 E2；DS 与 E2 统计上不可区分。修正后的 frozen 上层 Transformer 读出：纯 tail 0.649、最优 cls_hbar 0.562，仍低于 S/DS/E2；这不等于完整 fine-tune 的 T 也差，但纯 tail 线性头不是 T。s 的增益依赖它在谱内的位置：把 s 在图内打乱后，NLL 从 0.55585 退到 0.59642，接近 d-only 的 0.59879。

## 1. 设置

- cohort：`data/processed/step1_h4c_fixed180_a995_split.parquet`。
- val：1,534 图 / 96,097 个 record-weighted within-player pairs。
- test：1,362 图 / 838,959 pairs；player_id_base 簇 5,536 个（test）。
- β：每条臂在 val 上拟合后冻结；test 只评一次。
- 观测：fixed180_a995 的 record-weighted pairs（`fit_core_readout.pair_arrays`）。
- 共同图集：E2 / S / DS / T0 四臂完全相同的 1,534 val / 1,362 test 图。

### 臂

| 臂 | d | s / ds | 说明 |
|---|---|---|---|
| E2 | E2 fixed180 头 | 手写 gap `s_e2` | 旧基线 |
| **S** | E2 fixed180 头固定 | `s_i = w_s^T U([0,i])` | 主实验 1：显式 d+s |
| **DS** | 无 | `ds_i = w_ds^T U([0,i])` | 主实验 2：无 d 单头 |
| T0 | 无 | frozen U CLS + chart stats + 线性尾头 | 冻结 U 的尾头基线 |

- U：40 epoch masked-core pretrained 上层 Transformer，**冻结**；`z_i = U([0,i])`，causal。
- S / DS 的线性头都是 512 维；active-set BT + L-BFGS polish，2M train pairs，δ=0.035，λ=1e-3。
- E2：同一 fixed180 头，手写 gap，δ=0.035，κ=3，τ=10。

## 2. 主结果

test（β 在 val 冻结；record / pair / macro NLL，越低越好）：

| 臂 | record | pair | macro |
|---|---:|---:|---:|
| **S** | **0.556961** | **0.555850** | **0.565295** |
| DS | 0.558842 | 0.557865 | 0.567654 |
| E2 | 0.559046 | 0.558438 | 0.566310 |
| T0 | 0.670940 | 0.671112 | 0.671121 |

> **T0 是退化基线，不是公平的尾头实验。** `extract_prefix_states.py` 用 causal mask 保存 CLS；CLS 在位置 0，causal 下只能看自己。实测 16 张图的 causal CLS 逐位相同（std ~1e-7，max diff 0），所以 T0 的 `cls` 是常数，tail head 实际只用了 `g=[log_seconds, log_notes, empty_frac]`。0.671 是 g-only 模型的 NLL，不能用来评价上层 Transformer 的尾头。修正见 §4.1。

val（同口径）：

| 臂 | record | pair | macro |
|---|---:|---:|---:|
| S | 0.571661 | 0.582337 | 0.568268 |
| DS | 0.570632 | 0.581743 | 0.567026 |
| E2 | 0.574956 | 0.585936 | 0.571454 |
| T0 | 0.669221 | 0.673936 | 0.668029 |

**排序**：test record/pair 是 **S < DS < E2 << T0**；test macro 是 **S < E2 < DS << T0**。val 上 DS 略好于 S（record −0.0010），test 翻转，S 更好。

## 3. 配对 bootstrap（player_id_base 簇，2000 次）

| 对比 | 口径 | ΔNLL（A−B） | 95% CI | 结论 |
|---|---|---:|---|---|
| S − E2 | pair | **−0.002629** | [−0.004288, −0.001053] | 显著 |
| S − E2 | record | **−0.002117** | [−0.003562, −0.000753] | 显著 |
| S − DS | pair | **−0.002026** | [−0.003333, −0.000666] | 显著 |
| S − DS | record | **−0.001886** | [−0.002976, −0.000798] | 显著 |
| DS − E2 | pair | −0.000603 | [−0.002650, +0.001347] | 不显著 |
| DS − E2 | record | −0.000230 | [−0.002075, +0.001596] | 不显著 |

- **S 对 DS 的 gain 约 0.002 NLL，CI 不含 0**；显式拆出固定局部 d 有可测的 inductive bias。
- DS 和 E2 统计上不可区分；单头 ds 没有超过手写 E2。
- 最优 frozen 上层 Transformer 读出 `cls_hbar` 0.5624，仍差于 S 0.5570 / DS 0.5588 / E2 0.5590；纯 `tail` 0.6487 更弱。说明 frozen chart-level readout 不具竞争力，但不等于完整 fine-tune 的 T 也差。

## 4. s 的诊断

test 上逐 core 计算 `d = h @ w_e2`、`s = z @ w_s`：

- test chart-level `s_mean` 分位：median 0.529，IQR [0.367, 0.708]，min −1.07，max 2.13。
- test chart-level `s_std` 中位数 0.841。
- test 方差：between-chart `var(s_mean)=0.088`，平均 within-chart `var(s)=0.741`；**约 89% 的 s 方差在谱内**。
- test `corr(s_mean, d_mean)=0.209`；`corr(s_mean, x_e2)=0.210`；`corr(s_mean, x_s)=0.311`。
- val chart-level：`s_mean` median 0.570，IQR [0.376, 0.750]；`s_std` median 0.838；between `var(s_mean)=0.089`，within `var(s)=0.744`；`corr(s_mean,d_mean)=−0.057`，`corr(s_mean,x_e2)=−0.073`。
- **val/test 的 chart-level s 分布几乎一致**；`metrics_s.json` 里 val/test 全局 `s_mean` 的差别（0.186 vs 1.224）是 core 加权/长谱尾部造成的，不是 chart-level 分布偏移。
- 这些说明 s 主要是谱内修正，不是第二个全局难度。

### s 的数值范围（无 clip）

`S` 臂的 `s_i = w_s^T z_i` 没有做 clip；下面是全部有判定 core 上的原始范围。

| split | min | p0.1 | p1 | p50 | p99 | p99.9 | max | mean | std | frac<0 | frac>3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | −6.057 | −3.162 | −1.995 | 0.673 | 2.681 | 3.455 | 6.872 | 0.617 | 0.951 | 23.45% | 0.397% |
| val | −5.254 | −3.167 | −1.999 | 0.659 | 2.671 | 3.468 | 5.711 | 0.605 | 0.952 | 23.94% | 0.395% |
| test | −5.728 | −2.975 | −1.796 | 0.670 | 2.866 | 3.756 | 6.004 | 0.655 | 0.951 | 22.84% | 0.711% |

- 按判定质量加权的 test 分位：p0.1 −2.882、p1 −1.733、p50 0.609、p99 2.738、p99.9 3.572。
- chart-level `s_mean`：train median 0.580 / IQR [0.397, 0.749]；val 0.570 / [0.376, 0.750]；test 0.529 / [0.367, 0.708]。
- chart-level `s_std` 中位数约 0.839（range 0.35–1.68）。

**读法**：`s` 是**有符号**修正，不是 E2 那种非负 gap；约 23% 的 core 是负值，正负两端都到 ±5–6，但 99% 落在约 [−2.9, 2.9]。如果目标是“stamina 非负修正”，当前无约束线性头并不符合这个语义；要做非负 `softplus`/clip 版本需要单独重训和对照。

### 4.1 T0 的 CLS bug 与修正后的结果

- `extract_prefix_states.py` 的 causal forward 中，CLS 在位置 0；causal mask 让它只能看自己。实测 16 张图 causal CLS 逐位相同（std ~1e-7，max diff 0）。
- 因此旧 T0 的 `cls` 是常数；`fit_tail_head.py` 实际只用了 `g=[log_seconds, log_notes, empty_frac]`，0.671 是 g-only 模型的 NLL，不是上层 Transformer 的尾头。
- 修正后用 **bidirectional U** 重新提取，并比较四种 frozen readout（同一 fixed180 pair/β）：

| readout | test record | test pair | test macro |
|---|---:|---:|---:|
| `tail`（最后一个 core hidden） | 0.648707 | 0.645905 | 0.653493 |
| `tail_g` | 0.637783 | 0.634931 | 0.642336 |
| `tail_hbar` | 0.575620 | 0.575137 | 0.581739 |
| `cls_hbar`（双向 head CLS + hbar + g） | **0.562379** | **0.562179** | **0.569228** |
| S（结构化 d+s，参照） | **0.556961** | **0.555850** | **0.565295** |
| DS（单头 ds，参照） | 0.558842 | 0.557865 | 0.567654 |
| E2（参照） | 0.559046 | 0.558438 | 0.566310 |

- 读法：
  1. 纯 `tail` 很弱（0.649），加 `g` 到 0.638；**强的是 `hbar` 均值分支**，加到 0.576；head CLS 再降到 0.562。
  2. 最好的 frozen 读出 `cls_hbar` 仍比 S 差 **record −0.0054 / pair −0.0063 / macro −0.0039**，也比 DS/E2 略差。
  3. 所以“frozen 上层 Transformer 的 chart-level 读出”不具竞争力；**不能由此断言完整 fine-tune 的 T 也差**，但设计文档的 T 必须带 `hbar` + fine-tune，纯 tail 线性头不是它。
  4. S/DS/E2 不使用 CLS/tail，结论不受影响。

### shuffle 控制

把每张谱的 s 在 core 间随机置换（保留分布、破坏位置），用同一个 β 评 test pair NLL：

| 分数 | pair NLL |
|---|---:|
| S_orig | **0.555850** |
| S_shuffle | 0.596420 |
| d_only（s=0） | 0.598786 |

**打乱 s 后增益几乎全部消失**，接近 d-only；说明 S 的增益依赖 s 与谱内位置/前缀的对齐，不是“给每张图一个 s 分布”就能拿到。这是本轮最强的机制证据。

### 窗口消融：s 看 [0,i] vs [0,i-1]

把 `s_i` 的输入从 `z_i = U([0,i])` 换成 `z_{i-1} = U([0,i-1])`（同一 `w_e2`、同一 pairs、同一 fitter），test 上 **pair NLL +0.00093 [−0.00021, +0.00211]、record −0.00033**，谱面分相关 0.99。对照 shuffle 的 +0.0406，说明 **S 的增益来自前缀历史，不来自当前 core 的窗口**。代价：val 上 +0.004~0.005（显著），所以不能声称 `[0,i-1]` 更好；但它让 d 与 s 的输入不重叠，可以去掉“信息隔离”这条 caveat。详见 [fixed180_s_window_ablation.md](fixed180_s_window_ablation.md)。

### 语义：s 是 stamina 吗？

用本地玩家投票 tag（`chart_user_tags_1k.parquet`）检验 `streams/stamina` / `jumps/stamina`（test 191/1362 张），逐 core 的 `d_i, s_i` 来自 `prefix_s/cores/`。完整分析见 [fixed180_stamina_tag_semantics.md](fixed180_stamina_tag_semantics.md)。

| 检验 | 结果（test） |
|---|---|
| stamina 谱 `s_mean` 原始差 | +0.014 [−0.021, +0.051]，n.s. |
| 控制 d/length/star/bpm 后 | **−0.136 sd** [−0.270, −0.002] |
| 长度+难度最近邻匹配 | −0.024 [−0.064, +0.016] |
| `peak_lift = max(d+s) − max d` | stamina 0.067 vs rest 0.215（更小） |
| 谱内形状（后半−前半、时间斜率、corr(s,t)） | 与 rest 无差异 |
| 同 set 升速版（1.1–1.4x）残差 | 组内随 star **下降**（斜率 −0.054/star） |

结论：**s 不是 stamina**。谱形上所有谱共享同一条“开头低、约 40% 处到位、之后平台”的相对位置 ramp；stamina 谱没有额外的形状。`s` 实际是与同 core `d` 强负相关的校正项（`corr(s_i,d_i)=−0.464`，lag 0 最强），即把 d 的短时尖峰拉回去，再加一个轻微的位置 ramp 和谱级 offset（`s ~ 1 + t + d` 的 R²≈0.27）。

极端例子 beatmapsets/1098451（`Impossible`，senya / [Crz]Rachel，4.5 分钟连续 stream）：1.1x 版 `s_mean=0.973`（p91）、s 从 +0.6 升到 +1.4，但 1.0x 版只有 0.649（p55）；且 slope 最高的谱大多是 rate-up，不专属 stamina。

## 5. 解释

1. **d/s 切分有效**：S 显著优于 DS 和 E2；固定局部 d 提供了单头 ds 没有的 inductive bias。
2. **单头 ds 不够**：DS 与 E2 不可区分；把 `[0,i]` 表示直接压成一个标量，没有超过手写 gap。
3. **frozen 上层 Transformer 读出不够**：纯 `tail` 0.6487，`tail_hbar` 0.5756，最优 `cls_hbar` 0.5624，仍低于 S/DS/E2。这不等于完整 fine-tune 的 T 也差，但纯 tail 线性头不是 T。
4. **s 是位置相关的局部修正，不是 stamina**：89% 方差在谱内，shuffle 后增益消失；与同 core 的 d 负相关（−0.46），stamina tag 谱并不更高（控制后 −0.14 sd）。
5. **注意信息集**：s 看到 `[0,i]`，所以 S 不是“d 只看局部、s 只看历史”的完全解耦；S 的优势只能归因于固定局部 d 的 inductive bias，不能归因于信息隔离。

## 6. 限制与下一步

1. **单 seed / 单 split**：只跑了 seed 0 和 fixed180_a995 的 s1；需要 s2/s3 或换 pair 采样 seed 复现。
2. **T0 已修正**：纯 tail 弱、`cls_hbar` 0.562；下一步跑完整 T fine-tune（`hbar + g + CLS`，解冻 U，15k 步），才能回答“结构化 S vs 整谱 Transformer”。
3. **S 的 val 略差于 DS**：val record 0.5717 vs 0.5706；test 翻转。需要更多 seed 判断是否稳定。
4. **s 的全局 core 加权均值在 val/test 不同**（0.186 vs 1.224，见 `metrics_s.json`），但 chart-level 分布几乎一致（median 0.570 vs 0.529；within var 0.744 vs 0.741；between 0.089 vs 0.088）。全局均值受高 s 尾部和长谱权重影响，不是 chart-level 分布偏移；下一步检查长谱/尾部子组。
5. **s 的窗口消融已做**（见 [fixed180_s_window_ablation.md](fixed180_s_window_ablation.md)）：`[0,i-1]` 在 test 上只差 +0.0009（n.s.）、val 上差 +0.004~0.005；还差 `[0,i-k]`（k=5/10）的曲线。
6. **没有 full record-weighted training**：S/DS 训练用 `ptp.sample_pairs`（unweighted 2M），评测用 record-weighted；T0 训练是 record-weighted。需要统一训练权重做敏感性。

## 7. 产物

本地同步：`results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1_cloud/`

- `prefix_s/`：`w_s.npy`、`x_s_{val,test}.parquet`、`metrics_s.json`
- `prefix_ds/`：`w_ds.npy`、`x_ds_{val,test}.parquet`、`metrics_ds.json`
- `prefix_s_prev/`：`[0,i-1]` 消融的权重、分数与逐 core dump
- `tail_t0/`：`w_T0.npy`、`x_T0_{val,test}.parquet`、`metrics_T0.json`
- `x_e2_{threshold,mean}_{val,test}.parquet`、`w_e2.npy`、`history_core.json`
- `eval_e2_s_ds_t0.json`、`paired_fast.json`、`paired_S_vs_DS.json`
- 逐 core 分数：`prefix_s/cores/cores_{train,val,test}.parquet`、`charts_{train,val,test}.parquet`
- tag 语义检验：`stamina_tags/stamina_tags.json`、`stamina_tags.png`、`within_chart.parquet`
- 云端日志：`/root/DCR/logs/cpu_pipeline.log`、`/root/DCR/logs/dump_prefix_scores.log`

复现脚本：`scripts/run_cpu_pipeline_alt.sh`、`scripts/extract_prefix_states.py`、`scripts/probe_stamina_prefix.py`、`scripts/fit_tail_head.py`、`scripts/eval_scores_common.py`、`scripts/paired_bootstrap_scores.py`、`scripts/dump_prefix_scores.py`、`scripts/analyze_stamina_tags.py`。

## 8. 一句话结论

**在 fixed180_a995 上，显式 d+s 切分（S）显著优于无 d 单头（DS）和 E2，增益约 0.002 NLL；DS 与 E2 不可区分；s 的增益依赖谱内位置（shuffle 后消失），不是全局难度平移，也不是 stamina——它是与 d 负相关的谱内校正项。** 但这是单 seed、T0 不是完整 T，下一步需要 seed 复现、完整 T fine-tune 和 prefix 长度消融。
