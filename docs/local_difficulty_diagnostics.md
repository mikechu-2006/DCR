# 局部难度诊断：口径对齐、方差分解与 global-only 对照（H4c P4 s1）

2026-12-02 · 本地 CPU 复现 · 对应 shared task task-1

**一句话**：docs/threshold_pooling_results.md §8 的 +0.13（30 图 token 级、pooled）与
d_sunny.json 的 +0.37（1200 图 core 级、图内去趋势）**不可直接比较**；差距主要来自 30 图
样本（那 30 张是最容易、最同质的一批图），其次是 pooled vs 图内。core-level d 不是被全局
难度完全支配：judgement-weighted 下 chart 间方差只占 d 的 51%。在全局-only 打分上，
threshold 尾部比 chart mean 多提供信息（同头 ΔNLL −0.0067 ~ −0.0099，E2 的配对 CI 不含 0）；
而 s 在 mean 聚合上**没有**超过 mean d 的增量（反而 +0.0047 NLL），s 的收益只出现在
threshold 聚合/整条 pipeline 上。

本文件所有数字均可由
scripts/local_diag_alignment.py 与 scripts/prefix_swap_counterfactual.py 在本地复现
（CPU，全量约 89 s）；产物在 results/d2v_e1_e3/h4c/a20d/local_diag/。

---

## 1. 口径对齐：pooled / within-chart / within-chart detrended

### 1.1 三种相关

| 口径 | 定义 | 去掉了什么 |
|---|---|---|
| pooled | 把同一批图的所有单元（token / core）放在一起算 Spearman/Pearson | 不去任何东西；含 chart 间差异 |
| within-chart | 每图内单独算相关，再报 n / median / mean / 正比例 | 去掉 chart 均值（图间难度差） |
| within-chart detrended | 每图内先对 t 做线性回归取残差，再算图内相关 | 再去掉图内时间趋势（先易后难） |

三种口径的回答不同：pooled 主要回答"难图是否 d 也高"；within-chart 回答"同一张图内部，
更难的位置 d 是否更高"；detrended 回答"去掉整图随时间变难的趋势后，d 还剩多少局部信息"。

### 1.2 两份材料是什么

| | docs §8 pilot（token 级） | d_sunny.json（core 级 E2） |
|---|---|---|
| 图 | **30**（= 按 chart_id 排序后的前 30 张 test 图，已核对） | **1200**（1,362 张 test 图中 162 张无 Sunny 曲线） |
| 单元 | 29,652 个 scoring token（20 ms token 网格，p_i>0） | 341,416 个 0.6 s core（30-token core，n_i>0） |
| 特征/头 | 16 s 窗口 token cache 上的 per-token 头（w_tp_d100） | 54-token 独立块 core cache 上的 E2 core 头 |
| 标签对齐 | token 时间线性插值瞬时 Sunny | core 起点 +300 ms 插值瞬时 Sunny |
| 相关口径 | token 间 **pooled**（跨 30 图全部 token 一起算） | 图内 per-chart 相关，报 median/mean/正比例 |
| 上游脚本 | sunny_diag/analyze_inst.py（HPC） | scripts/analyze_d_sunny.py（本地已复现） |

补充核对（本地可复现）：
- 30 图 pilot 的 chart_id 列表与"排序后的前 30 张 test 图"完全一致（True）。
- 这 30 张图的 star 均值 4.22、sd 0.92；全部 1200 张是 5.22、sd 1.42。
- 这 30 张图的 judgement-weighted chart mean d 均值 −1.71、sd 0.54；全部 1200 张是 −0.85、sd 1.13。
  即 pilot 样本更容易、更同质，between-chart 方差小得多。

### 1.3 数字对照（Spearman）

| 层级/样本 | pooled | within-chart median | detrended median | 来源 |
|---|---:|---:|---:|---|
| token d vs inst Sunny，30 图 | **+0.133** | 未算（缺 token cache） | 未算 | docs §8（Spearman +0.133 / Pearson +0.158） |
| core d vs inst Sunny，30 图（同集） | **+0.132** | +0.222（n=30） | +0.212（n=30） | 本报告 scripts/local_diag_alignment.py |
| core d vs inst Sunny，1200 图 | **+0.598** | **+0.387**（n=1200） | **+0.367**（n=1200） | d_sunny.json，本地逐位复现 |
| core chart mean d vs star，30 图 / 1200 图 | +0.707 / +0.830 | — | — | 本报告 / d_sunny.json |
| token chart mean d vs star，30 图 | +0.494 | — | — | docs §8 |

把 gap 拆开看（+0.133 → +0.367，差 0.234）：
1. **样本（最大头）**：同是 core 级 pooled，1200 图 +0.598 → pilot 30 图 +0.132，差 0.466。
   这 30 张图 star 更集中、chart mean d 更同质，pooled 里的 between-chart 成分被拿掉了。
2. **pooled vs 图内**：1200 图上 +0.598 → +0.387（raw）→ +0.367（detrended），
   pooling 贡献约 0.21，去时间趋势再贡献约 0.02。
3. **粒度/头/标签**：在同样 30 图上，core 级 pooled +0.132 与 token 级 +0.133 几乎相同，
   说明在这批图上"token 头 vs core 头"的差别远小于样本差别；但 token 级的 within/detrended
   本地无法计算（缺 token cache），不能声称 token 级图内相关也是 +0.13。

pilot 自己的窗口级阶梯也说明口径能翻转符号（30 图、292 个 16 s 窗口）：
notemean vs 局部 Sunny 的 pooled Spearman = −0.016，但逐图中心化后的 pooled = −0.149，
逐图 within median = +0.245，detrended median = +0.095。**所以报相关必须带口径。**
（该窗口阶梯已复现，见 §1.4。）

### 1.4 复现核对

- 用 scripts/analyze_d_sunny.py 重跑 core 级：d_sunny.json 的 90 个统计量 max abs diff = 0。
- §8 窗口级 7 个数字逐条复现，abs diff ≤ 0.00055（如 notemean vs local −0.0164，
  中心化 notemean vs local −0.1490，x vs local +0.2292；文档中 "+0.105" 那一行其实只中心化了
  标签没中心化分数，按文档写法复现为 +0.1052，正确双边中心化是 +0.078）。
- 30 图同集 core 级 pooled +0.1323 vs 文档 token 级 +0.133。

### 1.5 这一节能说 / 不能说

能说：
- +0.13 与 +0.37 分别属于不同样本、不同粒度、不同相关口径，不能直接相减或并排。
- 在 1200 图全 test 上，core d 与瞬时 Sunny 的 pooled 相关 +0.60，去掉图间差异后 +0.39，
  再去时间趋势 +0.37；即图内仍有稳定的正局部信号（91% 图为正）。
- 30 图 pilot 的低相关主要是样本问题：这 30 张图本身就是最容易、最同质的一批。

不能说：
- 不能说 token 级 within-chart/detrended 相关是 +0.13（没有 token cache，未计算）。
- 不能用 30 图 pilot 的 +0.13 推断全 test token 水平，也不能用 core 级 +0.37 覆盖 token 级结论。

---

## 2. d / s / r 的方差分解（core_test_e2，394,004 cores / 1,362 charts）

做法：按 chart 做 between/within 分解。unweighted 每个 core 等权；judgement-weighted 以
n_i（core 内判定质量）为权重。chart bootstrap：对 1,362 张图有放回重采样 2,000 次，
报 between share 的 95% percentile CI（脚本 --n-boot 2000 --seed 0）。

| 变量 | 权重 | between share | 95% CI | within share | between sd | within sd |
|---|---|---:|---|---:|---:|---:|
| d | unweighted | **0.398** | [0.372, 0.422] | 0.602 | 1.011 | 1.242 |
| d | judgement-weighted | **0.513** | [0.484, 0.540] | 0.487 | 1.221 | 1.190 |
| s | unweighted | 0.038 | [0.035, 0.042] | 0.962 | 0.141 | 0.709 |
| s | judgement-weighted | 0.069 | [0.062, 0.075] | 0.931 | 0.201 | 0.741 |
| r | unweighted | 0.455 | [0.427, 0.482] | 0.545 | 0.921 | 1.008 |
| r | judgement-weighted | 0.577 | [0.544, 0.605] | 0.423 | 1.095 | 0.938 |

r = d + s 的加权方差账（raw 尺度）：var_d = 2.906，var_s = 0.589，var_r = 2.079，
cov(d,s) = −0.708；即 var_d 占 r 的 139.8%、var_s 占 28.3%、2cov 占 −68.1%。
**s 与 d 负相关，把 r 的方差压小了**（这也是 s 在 mean 聚合上帮倒忙的原因，见 §4）。

读法：
- core d 的图间成分 unweighted 40%、judgement-weighted 51%——d 同时含全局与图内成分，
  不是"几乎全由全局难度决定"；按判定质量加权后图间成分刚好过半。
- s 的 93–96% 方差在图内，图间几乎无差异，符合它是"历史修正"而非"整谱难度"的设计。

---

## 3. d / s 对 Sunny inst / prefix mean / prefix star 的相关（1200 图）

每图 ≥8 core 才计入 within/detrended；n 是有效图数。表内是 per-chart Spearman 的汇总
（within 与 detrended 用 median / mean / 正比例；pooled 是全部 core 一起算的 Spearman）。

| 相关对 | pooled Spearman | n 图 | within median | within mean | within 正比例 | detr median | detr mean | detr 正比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d vs inst | **+0.598** | 1200 | +0.387 | +0.384 | 0.922 | **+0.367** | +0.364 | 0.910 |
| s vs inst | −0.157 | 1200 | −0.152 | −0.153 | 0.229 | −0.157 | −0.159 | 0.222 |
| r vs inst | +0.637 | 1200 | +0.397 | +0.393 | 0.953 | +0.349 | +0.358 | 0.941 |
| d vs pref_mean | +0.430 | 1200 | +0.135 | +0.145 | 0.826 | +0.064 | +0.082 | 0.691 |
| s vs pref_mean | +0.051 | 1200 | +0.155 | +0.171 | 0.947 | **+0.228** | +0.225 | 0.946 |
| d vs pref_star | +0.383 | 879 | +0.108 | +0.118 | 0.766 | +0.034 | +0.055 | 0.605 |
| s vs pref_star | +0.058 | 879 | +0.159 | +0.172 | 0.961 | **+0.247** | +0.233 | 0.939 |

(核心相关 pooled Pearson：d vs inst +0.617；s vs pref_mean 的 pooled Spearman 只有 +0.05，
但图内/detrended 是 +0.23 —— 又一个 pooled 与图内不可混用的例子。)

读法：
- **d 携带"局部内容难度"**：图内去趋势 vs 瞬时 Sunny 中位数 +0.37、91% 图为正。
- **d 几乎不携带"前缀历史"**：vs prefix mean / prefix star 的 detrended 中位数只有
  +0.064 / +0.034（约一半图为正，接近噪声）。
- **s 才是历史信号载体**：vs prefix mean / prefix star 的 detrended 中位数 +0.228 / +0.247，
  94% 图为正；s vs inst 则是负的（−0.16），符合"前面越难/越满，当前修正越大"的
  gap 算子行为（s = clip(F − d)，d 高时 s 小）。

---

## 4. Score-level global-only 对照（同一 test pair 集，pair NLL，val-β 冻结）

### 4.1 口径

- **同一 test pair 集**：step1_h4c_s1.parquet 的 test 1,362 图 / 136,670 行 /
  6,334 个 player 段内全部无序对 = **3,517,875** 个比较；tie 记 0.5。
- **pair NLL** = (1/N_pairs) Σ [log(1+exp(β(d_j−d_i))) − y·β(d_j−d_i)]，d 越高越难，
  与 docs/rank_protocol.md rank-v1 的 pair 口径一致。
- **β 在 val 拟合后冻结**：四个臂的 β 直接取 results/d2v_e1_e3/h4c/a20d/history_core/s1/
  history_core.json（probe_history_core.py 在 val 的全量 within-player 比较上按 pair 口径
  拟合）。本地把 β 优化器换成 rank-v1 的导数二分重拟合（test 上做一致性检查），
  β 最大差 1.3e-6、NLL 最大差 1.5e-13，两种优化器等价。
- （a）的 test 分数表不在本地（需要 core cache 重算 val/test mean 分数）；其余三列在本地
  逐位重算并与 history_core.json 对齐：e0_threshold / e2_threshold abs diff = 0，
  e2_mean abs diff = 1.8e-8。

### 4.2 表 4A：仓库四臂（每个分数用自己 val 冻结的 β）

| 分数 | 说明 | val 冻结 β | test pair NLL | 本地重算 |
|---|---|---:|---:|---|
| (a) e0_mean | judgement-weighted chart mean d（E0 头，s=0） | 1.220839 | 0.583472 | 无本地分数表，取 history_core.json |
| (b) x_e0 | threshold 聚合，s=0 | 1.090093 | 0.576778 | 0.576778 |
| (d) e2_mean | judgement-weighted mean d + mean s | 1.120255 | 0.579988 | 0.579988 |
| (c) x_e2 | threshold 聚合，r=d+s | 1.006349 | **0.570041** | 0.570041 |

（同样本 sort：**x_e2 < x_e0 < e2_mean < e0_mean**。）

同头单因素比较（用 4A 可以直接读）：
- **threshold vs chart mean**：E0 头（s=0）0.576778 − 0.583472 = **−0.006694**；
  E2 头（含 s）0.570041 − 0.579988 = **−0.009947**。尾部聚合在两臂都比均值聚合好，
  且 s 存在时收益更大（交互约 −0.0033）。
- **s 的臂级增量**（仓库 paired bootstrap）：
  E2−E0 threshold **−0.006737**，95% CI [−0.007813, −0.005583]；
  E2−E0 mean **−0.003484**，CI [−0.004462, −0.002533]。两个 CI 都不含 0。

### 4.3 表 4B：固定 E2 头、同一 core 表的 {mean, threshold} × {d, d+s}

（β=test 最优只作"信息上限"诊断；同 β 行才是同一尺度下的可控比较。）

| 分数 | test 最优 β | test NLL | β=1.1203(E2 mean) | β=1.0063(E2 thr) |
|---|---:|---:|---:|---:|
| mean d | 0.9857 | 0.573836 | 0.575326 | 0.573872 |
| mean r = mean d + mean s | 1.0866 | 0.579912 | 0.579988 | 0.580361 |
| thr d | 0.6795 | 0.595551 | 0.621428 | 0.610458 |
| thr r = x_e2 | 0.9480 | **0.569723** | 0.572379 | 0.570041 |

player-cluster paired bootstrap（2,000 次，6,334 段）：

| 对比 | ΔNLL（A−B） | 95% CI | 结论 |
|---|---:|---|---|
| mean r − mean d（同 β 1.1203） | **+0.004662** | [+0.003471, +0.005777] | s 在 mean 聚合上是**负**增量 |
| mean r − mean d（各自 test 最优 β） | +0.006152 | [+0.005595, +0.006727] | 同上，且更保守 |
| thr r − thr d（同 β 1.0063） | **−0.040417** | [−0.042606, −0.038197] | 同一头上，s 对 threshold 聚合影响巨大 |
| thr r − thr d（各自 test 最优 β） | −0.025510 | [−0.027719, −0.023400] | 同上 |
| thr r − mean r（协议 β） | −0.009947 | [−0.011074, −0.008822] | 尾部聚合优于均值聚合 |
| thr d − mean d（各自 test 最优 β） | +0.021716 | [+0.019589, +0.023940] | 只用 d 做 threshold 反而更差 |
| thr r − mean d（thr 用协议 β，mean d 用 test 最优 β，偏向 mean d） | −0.003795 | [−0.004734, −0.002836] | 即使给 mean d 最好尺度，尾部仍更好 |

**关键回答**：
1. **threshold 的尾部是否比 chart mean 多提供信息？是。** 同头、同 pair 集、β 冻结下，
   threshold 比 mean 低 0.0067（E0）~0.0099（E2）NLL。E2 的同头配对 player-cluster CI
   是 [−0.0111, −0.0088]，不含 0；E0 的 −0.0067 只有点估计（本地没有 E0 mean 的 test 分数表，
   做不了配对 bootstrap），但方向与 E2 一致。
   在 E2 头上，即使给 chart mean d 一个 test 最优（乐观）β，threshold 仍低 0.0038
   （CI [−0.0047, −0.0028]）。
2. **s 是否在 mean d 之上有增量？没有。** 固定 E2 头、固定 β，mean d+mean s 比 mean d
   高 0.0047 NLL（CI [+0.0035, +0.0058]），test 最优 β 下高 0.0062。
   原因是 s 与 d 负相关（图级 Spearman −0.72 / 全部 core Pearson −0.68），
   mean s 加进去部分抵消了难度信号（§2 的 var 账也显示 cov(d,s)<0）。
   s 的价值只出现在 threshold 聚合（thr r vs thr d −0.040）与整条 E2 pipeline
   （x_e2 vs x_e0 −0.0067，但这一条混着头不同，不能单独归因给 s）。
   注意：E2 mean 臂比 E0 mean 臂好 0.00348，但本地无法把该差分解成 head vs s
   （缺 E0 mean 的 test 分数表）；表 4B 说明至少在 E2 头下，mean 聚合的收益不是 s 带来的。

### 4.4 delta 敏感性（诊断，非协议）

threshold 对 delta 的 test 最优 NLL（每个 delta 各自重拟 β）：

| delta | 0.01 | 0.02 | 0.035 | 0.05 | 0.1 |
|---|---:|---:|---:|---:|---:|
| thr r（d+s） | 0.574252 | 0.571290 | **0.569723** | 0.569261 | 0.568942 |
| thr d（仅 d） | 0.613923 | 0.604537 | 0.595551 | 0.589687 | 0.579471 |

thr r 在 0.01–0.1 都优于 chart mean d（0.5738），结论不依赖 delta；thr d 随 delta 增大
单调逼近 mean d（delta→∞ 时 threshold 解 = 加权均值），说明"只用 d 的 threshold"本身
不是有信息的分数，E0 臂的阈值分数是其头专门拟合出来的。

### 4.5 这一节能说 / 不能说

能说：
- 在同一 test pair 集、val-β 冻结、rank-v1 pair 口径下，threshold 尾部聚合稳定优于
  judgement-weighted chart mean（两臂点估计同向；E2 的同头 player-cluster CI 不含 0，
  E0 只有点估计）。
- s 在 mean 聚合上没有超过 mean d 的增量，反而更差；s 的信号必须经过 threshold 聚合
  或历史算子才体现。
- 四个分数在本地的复现与仓库数字一致（≤1.8e-8），β 优化器口径差 <1.3e-6。

不能说：
- 不能说 "E2 mean 比 E0 mean 好 0.00348 就是 s 的功劳"（混着头；本地无 E0 mean 分数表）。
- 不能说 "threshold 比 mean 好" 完全与 β 无关（β 不同）；但 table 4B 的同 β/乐观 β 对照
  已经把这一点压到 0.0038 以上。
- 这些是 score-level（整谱）NLL 差异，不能直接解读成"玩家在局部的表现差异"。

---

## 5. 前缀反事实

### 5.1 合成 smoke（本地，scripts/prefix_swap_counterfactual.py --mode synthetic）

设置：120 个 0.6 s core，真实 E2 gap 算子（kappa=3，tau=10，cadence=0.6 s），
前缀长度 30。两个反事实：
- **history-only**：内容 d 完全不变，只把 s 的输入 d0 前缀换掉；
- **content**：d 与 d0 的前缀一起换成另一张"谱"。

结果：
- history-only：**E0（s=0）chart score 严格不变（True）**；E2 mean Δ = +0.0424，
  threshold Δ = +0.0022；s 的绝对差在 swap 边界 0.457，到最后一个 core 衰减到 0.0056
  （几何核 rho = exp(−0.6/10) = 0.9418 逐 core 衰减，叠加 clip 后只剩 0.006 量级）。
- content：未替换 core 的 d 逐位不变（True）；E0 mean Δ = −0.4528、threshold Δ = −0.0390；
  E2 mean Δ = −0.3983、threshold Δ = −0.1323。
- 长度扫描（5/15/30/60/90 个 core）：history-only 的 E2 mean Δ 从 +0.022 增到 +0.190，
  而 E0 Δ 恒为 0；content 的 E0 mean Δ 从 −0.109 增到 −1.245。

**结论（结构层面）**：30-token core 由 54-token 块独立编码，远端前缀不可能改变任一 core 的
h/d。因此 chart score 的前缀依赖只有两个来源：(i) 前缀 core 自身的内容贡献，
(ii) 历史算子 s。**d 本身没有被前缀"全局化"的通道。**

### 5.2 窗口级小样本（本地，12 张 test 图）

用 data/processed/h4c_a20d_window_vectors/test.parquet（16 s 窗口均值 h）+
w_tp_d100_l0.001.npy。对每张图取前 1/3（2–7 个）有效窗口，替换成"轻前缀"与"重前缀"
两张 donor 图的同长度窗口特征（feature-level 替换；窗口特征本身由独立编码得到，
见 scripts/precompute_window_vectors.py），重算 chart score（mean 用 frames_used 加权；
threshold delta=0.035，权重同为 frames_used = 判定质量代理）。

| 指标 | 轻前缀替换 | 重前缀替换 |
|---|---:|---:|
| mean chart score Δ 中位数 | **−0.219**（11/12 为负或 0，其中 1 张严格不变） | **+0.311**（9/12 为正） |
| threshold chart score Δ 中位数 | **0.000**（8/12 严格不变，4 张小幅为负，最负 −0.214） | **+1.292**（10/12 为正） |

读法（注意这是 feature-level 聚合反事实，不是重新编码）：
- mean 聚合对前缀内容线性敏感，换轻前缀就降、换重前缀就升。
- threshold 聚合对"变轻的前缀"基本不敏感（8/12 严格不变，4 张小幅为负，|Δ|≤0.21；
  tail 由后半段决定），但对"变重的前缀"敏感（重前缀会进入 tail）。
  这再次说明**尾部聚合 = 只读最难的段**，与 §4 "threshold 比 mean 多提供信息" 一致。

局限：12 图、最多 7 个窗口、16 s 窗口粒度、w 是 per-token 头而非 core 头；
未替换窗口的 h 在真实重编码下也应当不变，但本地没有 checkpoint 无法做重编码验证（见 5.3）。

### 5.3 真实 core cache + checkpoint 路径（本地未跑：缺数据）

本地缺失清单（脚本 --mode core 会写进 prefix_swap_core_requirements.json）：
- data/processed/h4c_a20d_core_states/test（core cache，本地没有；train/val/test 都没有）
- results/d2v_e1_e3/h4c/a20d/history_core/s1/w_e2.npy（E2 头权重，只在 HPC 产出）
- E2 的冻结快照头 w_init.npy / w0（probe_history_core.py 当前没有把 init 头存盘）
- a20d pretrain checkpoint（runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt，本地没有；
  本地 runs/d2v_e1_e3/h4c/a20d/train/D/s1/last.pt 是行为微调臂 D，不是 pretrain）

HPC 上跑真实反事实（脚本已实现 history-only 与 content 两种变体，并支持
--check-against 对 core_test_e2.parquet 复核 d/s 复现）：

    python scripts/extract_core_states.py \
        --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
        --split-table data/processed/step1_h4c_s1.parquet --splits train,val,test \
        --out-dir data/processed/h4c_a20d_core_states --device cuda
    python scripts/probe_history_core.py \
        --core-cache data/processed/h4c_a20d_core_states \
        --split-table data/processed/step1_h4c_s1.parquet --arms e0,e2 \
        --out-dir results/d2v_e1_e3/h4c/a20d/history_core/s1
    # 先把 E2 的 init 快照头另存为 w_init.npy（probe_history_core 目前只存 w_e0/w_e2），
    # 或在 HPC 上重跑一次 noteweight 初始化并把 w0 存盘。
    python scripts/prefix_swap_counterfactual.py --mode core \
        --core-cache data/processed/h4c_a20d_core_states --split test \
        --w-d results/d2v_e1_e3/h4c/a20d/history_core/s1/w_e2.npy \
        --w-init <w_init.npy> --charts 16 --swap-frac 0.25 \
        --check-against results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/core_test_e2.parquet \
        --out-dir results/d2v_e1_e3/h4c/a20d/local_diag

---

## 6. 结论

### 6.1 直接回答

1. **per-token/per-core 的 d 是否被全局难度支配？**
   在 core 级、judgement-weighted 口径下，chart 间方差占 d 的 51%，图内占 49%——
   d 同时含全局与局部成分，不能说被全局支配。token 级无法直接做同样分解（缺 token cache），
   但 30 图 pilot 的 +0.13 主要是样本（最容易、最同质的 30 张图）导致，不是"token d 全被
   全局难度吃掉"。
2. **core-level d 是否有足够局部信号？**
   有：图内去趋势 vs 瞬时 Sunny 中位数 +0.367、91% 图为正；对 prefix mean/star 的
   detrended 相关只有 +0.064/+0.034，即 d 是"局部内容"信号、不含历史。历史信号在 s
   （vs prefix mean/star detrended +0.23/+0.25）。
3. **threshold 尾部是否比 chart mean 多提供信息？**
   是。同一 test pair 集、val-β 冻结、同头比较：E0 −0.0067、E2 −0.0099 NLL
   （E2 的 player-cluster CI [−0.0111, −0.0088] 不含 0；E0 只有点估计）；
   给 mean d 乐观 β 后仍差 −0.0038（CI [−0.0047, −0.0028]）。
4. **s 是否在 mean d 之上有增量？**
   mean 聚合：没有，反而 +0.0047（CI [+0.0035, +0.0058]），因为 s 与 d 负相关、
   相互抵消。threshold 聚合：s 非常关键（thr r vs thr d −0.040）。整条 E2 pipeline 的
   收益（x_e2 0.570041 vs x_e0 0.576778，−0.0067）混着头与 s，不能单独归因。

### 6.2 能说 / 不能说

能说：
- 所有 §1–§4 数字本地可复现；§5 的合成/window 小样本可复现；真实 core 反事实脚本可运行。
- 30 图 pilot 的低相关主要来自样本，不是 pooled/within 的口径差异（同集 core 级 pooled
  +0.132 ≈ token +0.133）。
- threshold 尾部聚合优于 chart mean；s 的历史信号只在 threshold/pipeline 上兑现。

不能说：
- 不能说 token 级图内相关也是 +0.1x 量级（未计算）。
- 不能说 E2 mean 臂的 +0.00348 来自 s（缺 E0 mean 分数表，无法分解 head vs s）。
- 不能把 score-level NLL 差异外推成玩家局部表现或因果机制。
- 不能把本地 12 图窗口级反事实外推成 core 模型结论（粒度、头、样本都不同）。

### 6.3 下一步最该跑什么

1. **HPC：导出 E0/E2 的 val/test mean 分数表**（probe_history_core.py 已写 x_*_val.parquet，
   只是没回传；再加 x_*_mean_test.parquet），这样 (a) mean d 也能按 rank-v1 在 val 拟合 β，
   把 4A 的四臂比较变成完全同协议，并分解 E2−E0 mean 的 head vs s。
2. **HPC：token cache 上算 token 级 within-chart / detrended**（30 图 pilot 的 token 子集 +
   全 test 抽样 200–300 图），直接回答"token 级图内相关是多少"，与 core 级 0.367 对照。
3. **HPC：跑 scripts/prefix_swap_counterfactual.py --mode core**（16 图，history-only 与
   content 两种），验证 E0 分数严格不变、E2 只经 s 变化，并量化前缀 swap 对 threshold
   chart score 的影响。
4. 之后才考虑 Sunny 初始化子臂 / E3 刷新等建模改动。

---

## 7. 复现

    # 1) §1–§4（约 89 s，CPU）
    python scripts/local_diag_alignment.py

    # 2) §5 合成 smoke / 窗口级 / core 路径（core 在本地只写 requirements）
    python scripts/prefix_swap_counterfactual.py --mode synthetic
    python scripts/prefix_swap_counterfactual.py --mode window --charts 12
    python scripts/prefix_swap_counterfactual.py --mode core

    # 3) 交叉核对（可选）：重跑原分析脚本对比 d_sunny.json
    python scripts/analyze_d_sunny.py \
        --cores results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/core_test_e2.parquet \
        --sunny results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/sunny_curves_test.jsonl \
        --x-e2 results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/x_e2_threshold_test.parquet \
        --x-e0 results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/x_e0_threshold_test.parquet \
        --out /tmp/repro_d_sunny.json

## 8. 产物

| 文件 | 内容 |
|---|---|
| results/d2v_e1_e3/h4c/a20d/local_diag/variance_decomposition.{json,csv} | §2 方差分解 + bootstrap CI |
| results/d2v_e1_e3/h4c/a20d/local_diag/sunny_correlations.{json,csv} | §3 core 级相关（与 d_sunny.json 逐位一致） |
| results/d2v_e1_e3/h4c/a20d/local_diag/pilot_alignment.{json,csv} | §1 30 图同集 core 级 + pilot 窗口阶梯 + §8 复现 |
| results/d2v_e1_e3/h4c/a20d/local_diag/score_comparison.{json,csv} | §4 协议表、同头 2×2、配对 delta、delta 扫描 |
| results/d2v_e1_e3/h4c/a20d/local_diag/alignment_checks.json | 复现/口径核对（含 d_sunny max diff=0、NLL diff≤1.8e-8、β 优化器差≤1.3e-6） |
| results/d2v_e1_e3/h4c/a20d/local_diag/prefix_swap_synthetic.json | §5.1 合成 smoke |
| results/d2v_e1_e3/h4c/a20d/local_diag/prefix_swap_windows.{json,csv} | §5.2 12 图窗口级反事实 |
| results/d2v_e1_e3/h4c/a20d/local_diag/prefix_swap_core_requirements.json | §5.3 本地缺失清单 + HPC 命令 |
| results/d2v_e1_e3/h4c/a20d/local_diag/manifest.json | 运行参数、耗时 |
| scripts/local_diag_alignment.py | §1–§4 复现脚本 |
| scripts/prefix_swap_counterfactual.py | §5 复现脚本（synthetic/window/core 三模式） |

**只新增，未修改现有 results/docs/scripts。**
