# 按物量（ACC 贡献）聚合 16 s 窗口：H4c s1 首次 A/B

> 2026-11-29。状态：**冻结 a20d 窗口向量 + 线性 BT 头的单 split 探针**。
> 它只回答“只改窗口聚合方式有没有收益”，不是 E1 端到端训练结论；
> E1 / D 臂需要用同一改动重训后才能引用到主表。

## 0. 一句话

**有收益。** 把窗口权重从“有效帧数”换成“窗口内音符数”（osu!mania 每个 note
对 ACC 贡献一个判定），在 H4c s1 上：

* 相对 **当前 `encode()` 的按有效帧数加权**（`frameweightl2`）：
  test pair-NLL **0.580758 → 0.574732（−0.006026）**；
  paired player CI [−0.006477, −0.005566]，chart CI [−0.009012, −0.003213]。
* 相对旧探针的等权 `meanl2`：**−0.006731**，player CI [−0.007373, −0.006086]。
* 换一组 4M 训练对采样种子：**−0.006586**，方向和量级不变。
* 安慰剂：把 note 权重在窗口间打乱后，test NLL 0.582529（比 `meanl2` 还差
  +0.001066）；说明收益来自权重与内容的对应，不是任意非均匀加权。
* 逐玩家 l 加权 Spearman：`frameweightl2` 0.5398 → `noteweightl2` **0.5538**。

作为参照，同一 H4c s1 的 **D 臂**（behavior-tuned 编码器 + MLP 头，端到端）是
**0.567756**。物量聚合把内容-only 线性臂从 0.5808 拉到 0.5747，仍比 D 臂差
0.006976；它说明“聚合方式本身”有独立收益，但不替代行为微调，需要在 D 臂上重训
才能判断两者是否叠加。

收益不是“去掉空窗口”或“修正最后一个不足 16 s 的窗口”：这两个对照分别只有
−0.00103 和 −0.00071；物量加权在它们之上还有 −0.0060。

## 1. 改了什么

当前 `scripts/step2_chart_encoder.py::encode` 的聚合是

$$
v_{m,w}=\frac{1}{V_{m,w}}\sum_{t\in w} e_{m,t},\qquad
z_m=\mathrm{Norm}\!\left(\frac{\sum_w V_{m,w}\,v_{m,w}}{\sum_w V_{m,w}}\right),\qquad
d_m=h_\phi(z_m),
$$

其中 \(V_{m,w}\) 是窗口 \(w\) 的有效输出帧数。因为除最后一个窗口外每个窗口都是
16 s，这等价于“按时间/帧数加权”，也就是本轮要改的 mean-pooling。

物量聚合只换窗口权重：

$$
z_m=\mathrm{Norm}\!\left(\frac{\sum_w n_{m,w}\,v_{m,w}}{\sum_w n_{m,w}}\right),
$$

\(n_{m,w}\) 是窗口 \(w\) 内的 note onset 数（16 s，100 Hz）。在 osu!mania 里
每个 note 对 ACC 贡献一个判定，因此 \(n_{m,w}/\sum_w n_{m,w}\) 就是该时段对
整张图 ACC 的份额。对线性头，这正好等于“逐窗口难度分的 note-share 加权平均”：

$$
d_m=\sum_w \frac{n_{m,w}}{\sum_{w'} n_{m,w'}}\,(v_{m,w}\cdot w)+b.
$$

**只改这一项**：窗口向量、窗口内均值、训练对、test 对、β 拟合、L2/λ 全部不变。

## 2. 设置

* 数据：H4c s1（chart-disjoint），13,575 train / 1,534 val / 1,362 test 图；
  H4c 的 16,556 图里 16,471 有窗口向量，测试 1,362 图全覆盖。
* 特征：冻结 a20d 窗口向量，512 维，16 s，`max_windows=24`
  （`data/processed/h4c_a20d_window_vectors`）。
* 训练：4,001,284 个 train pair（从 36,904,129 个中采样），408,315 val pair，
  3,517,875 test comparisons（501,156 个唯一图对，6,066 个 player cluster）。
* 头：线性 Bradley–Terry，L-BFGS，λ=1e-3；β 只在 val 上拟合，test 用同一 β。
* 物量表：`scripts/build_window_note_counts.py` 从 `data/osu_cache` 逐窗口数
  onset；与 `OsuMania.n_notes` 口径一致（LN 只算头，不算尾判定）。
* 对照：`frameweight*` 是 `encode()` 同口径的按有效帧数聚合（100 Hz vs
  50 Hz 只差 `valid_out=(valid_in+1)//2` 的 1 帧取整），`mean*` 是旧探针的
  等权窗口均值，`nonempty*` 是只保留有音符窗口的等权均值。

## 3. 主结果

**L2 归一化 + 线性头（与官方 Linear 臂同族）**

| 聚合 | 窗口权重 | val NLL | test NLL | Δ test vs `frameweightl2` |
|---|---|---:|---:|---:|
| `frameweightl2`（当前权重 + L2，= `encode()`） | \(V_w\) | 0.590698 | 0.580758 | — |
| `meanl2`（旧探针 Linear 臂） | 1 | 0.592629 | 0.581463 | +0.000705 |
| `nonemptyl2` | \(1[n_w>0]\) | 0.591642 | 0.580433 | −0.000325 |
| `sqrtnoteweightl2` | \(\sqrt{n_w}\) | 0.588210 | 0.576556 | −0.004202 |
| **`noteweightl2`** | \(n_w\) | **0.587557** | **0.574732** | **−0.006026** |
| `noteweight2l2` | \(n_w^2\) | 0.587859 | 0.573469 | −0.007289 |

**不做 L2 归一化（与 `mean`/`noteweight` 同族，直接在线性头上比较）**

| 聚合 | 窗口权重 | val NLL | test NLL | Δ test vs `frameweight` |
|---|---|---:|---:|---:|
| `frameweight`（当前权重，不做 L2） | \(V_w\) | 0.594057 | 0.585703 | — |
| `mean` | 1 | 0.595595 | 0.585944 | +0.000241 |
| `nonempty` | \(1[n_w>0]\) | 0.594670 | 0.584571 | −0.001132 |
| **`noteweight`** | \(n_w\) | **0.588724** | **0.575396** | **−0.010307** |
| `noteweight2` | \(n_w^2\) | 0.587816 | 0.573054 | −0.012649 |

配对 bootstrap（同一 test pair 集，player-cluster / chart-cluster）：

| 对比 | Δ test NLL | player CI | chart CI | P(Δ<0) |
|---|---:|---|---|---:|
| `noteweightl2 − frameweightl2` | **−0.006026** | [−0.006477, −0.005566] | [−0.009012, −0.003213] | 1.000 |
| `noteweight − frameweight` | **−0.010307** | [−0.010988, −0.009694] | [−0.014885, −0.006197] | 1.000 |
| `noteweightl2 − meanl2` | −0.006731 | [−0.007373, −0.006086] | [−0.009686, −0.003739] | 1.000 |
| `noteweightl2 − nonemptyl2` | −0.005701 | [−0.006315, −0.005080] | [−0.008663, −0.002563] | 1.000 |
| `frameweightl2 − meanl2` | −0.000705 | [−0.001072, −0.000347] | [−0.002620, +0.001209] | 1.000 |
| `noteweightl2 − noteweight` | −0.000664 | [−0.001221, −0.000099] | [−0.003597, +0.002219] | 0.990 |

最后一行说明 **L2 与不 L2 的差别在 chart 口径下不显著**；主结论应落在
“物量 vs 当前聚合”，而不是“必须加 L2”。

## 4. 排除其他解释

* **不是只去掉空窗口**：99.13% 的有效窗口本身有音符；`nonemptyl2` 只比
  `meanl2` 好 −0.00103，`nonempty` 只比 `mean` 好 −0.00137。
* **不是只修最后一个不足 16 s 的窗口**：`frameweightl2` 相对 `meanl2` 只有
  −0.000705；物量加权在当前 frame 加权之上还有 −0.006026。
* **不是极端地只看少数窗口**：note 权重的有效窗口数
  \(1/\sum_w (n_w/\sum n)^2\) 均值 9.02，活跃窗口均值 9.86（92%），权重变化是温和的。
* **不是窗口向量模长的 artifact**：窗口向量模长与音符密度几乎不相关
  （Pearson −0.006，Spearman −0.131）；pooled 模长与密度也只有 −0.18。
* **不是“任意非均匀加权”的正则化**：把每张图的 note 权重在活跃窗口间打乱
  （保留权重多重集、破坏与内容的对应），`shufflenotel2` test NLL 0.582529，
  比 `meanl2` 还差 +0.001066；物量加权比打乱版好 −0.007797
  （player CI [−0.008552, −0.007048]）。见 §5.5。
* **不是换了一批测试图**：所有池化用同一 1,362 test 图、同一 501,156 个图对、
  同一 3,517,875 个比较。

## 5. 稳健性

### 5.1 训练对采样种子

| seed | `meanl2` | `noteweightl2` | Δ | player CI |
|---:|---:|---:|---:|---|
| 0 | 0.581463 | 0.574732 | −0.006731 | [−0.007373, −0.006086] |
| 1 | 0.581386 | 0.574800 | −0.006586 | [−0.007236, −0.005933] |

两次的 head 都用 4M 个重新采样的 train pair 拟合，Δ 只差 0.00015。

### 5.2 权重指数 α（\(n_w^\alpha\)）

| α | 权重 | val NLL | test NLL |
|---:|---|---:|---:|
| 0 | 1（等权） | 0.592629 | 0.581463 |
| 0.5 | \(\sqrt{n_w}\) | 0.588210 | 0.576556 |
| 1 | \(n_w\) | **0.587557** | 0.574732 |
| 2 | \(n_w^2\) | 0.587859 | **0.573469** |

val 在 α=1 最好；test 上 α=2 再低 0.001263（player CI [−0.001501, −0.001035]，
chart CI [−0.002839, +0.000185]）。按 val 选 α=1，它也是“ACC 份额”的理论值；
α=2 只作为“更集中”的敏感性，不应据 test 反推 α=2 为主方法。

### 5.3 逐玩家 Spearman（min_l=10，l 加权）

| 聚合 | lw | macro |
|---|---:|---:|
| `meanl2` | 0.53492 | 0.51775 |
| `frameweightl2` | 0.53978 | 0.52402 |
| **`noteweightl2`** | **0.55383** | **0.53915** |
| `mean` | 0.52785 | 0.51220 |
| `frameweight` | 0.53023 | 0.51495 |
| **`noteweight`** | **0.55475** | **0.54188** |

### 5.4 按星数分桶（按比较中较难一张图的 star 分桶）

| star | comparisons | `meanl2` | `noteweightl2` | Δ (L2) | `mean` | `noteweight` | Δ (raw) |
|---|---:|---:|---:|---:|---:|---:|---:|
| (0, 3.5] | 12,426 | 0.68668 | 0.67428 | −0.01240 | 0.67642 | 0.66496 | −0.01145 |
| (3.5, 4.5] | 144,541 | 0.64425 | 0.63838 | −0.00587 | 0.63936 | 0.63278 | −0.00657 |
| (4.5, 5.5] | 936,132 | 0.62197 | 0.61933 | −0.00264 | 0.62003 | 0.61774 | −0.00228 |
| (5.5, 99] | 2,424,776 | 0.56154 | 0.55321 | −0.00833 | 0.56914 | 0.55517 | −0.01397 |

四个星段全部变好；高星段（占 69% 的比较）和低星段增益最大，中间段最小。
分数层面 mean 与 note 的 Spearman 是 0.990：排序整体很像，增益来自细微重排。

### 5.5 安慰剂：打乱窗口权重

把每张图的 \(n_{m,w}\) 在它的活跃窗口间随机置换（权重多重集不变，但与窗口内容
的对应被打乱），再重训同一个线性头：

| 聚合 | val NLL | test NLL | Δ test vs `meanl2` |
|---|---:|---:|---:|
| `meanl2` | 0.592629 | 0.581463 | — |
| **`noteweightl2`** | **0.587557** | **0.574732** | **−0.006731** |
| `shufflenotel2` | 0.592005 | 0.582529 | +0.001066 |

`noteweightl2 − shufflenotel2 = −0.007797`，player CI [−0.008552, −0.007048]，
chart CI [−0.012422, −0.003239]。**收益依赖权重和音符内容的对应**，不是只要
“非均匀权重”就有。

## 6. 限制

1. **不是端到端 D 臂**：这里用冻结的 a20d 内容编码器 + 线性头；E1/D 臂是
   behavior-tuned 编码器 + MLP 头（H4c s1 test NLL 0.567756）。本结果只说明
   “聚合方式本身”值得端到端重训。
2. **只改了窗口级权重**：窗口内仍是有效帧均值。按帧级 note 加权需要在
   `encode()` 里改 frame pooling 并重新跑编码器。
3. **note 数只算 onset 对象**：osu!mania 的 LN 尾判定是否算 ACC 贡献取决于
   计分口径；测试图 LN 比例均值约 19.6%。若按判定数加权，需要
   `n_notes + n_holds` 的敏感性，未跑。
4. **24 窗口 / 384 s 截断**：与 D 臂评测协议一致（coverage mean 0.9936），
   但超长图后段不参与聚合。
5. **单 split / 单数据**：仅 H4c s1；没有 P2、randommerge、5 个划分种子。
6. **H4 test 高星偏置**：star 均值 4.72，低星桶只有 0.35% 的比较。
7. **β 在 val 上拟合**：沿用统一口径；没有在 test 上重拟合。

## 7. 产物与复现

产物（JSON 入库；parquet/npy 按仓库规则不入库）：

~~~text
results/d2v_e1_e3/h4c/a20d/pool_ablation_frame/s1/       # 当前 encode vs 物量
  pool_ablation.json, pool_paired.json
results/d2v_e1_e3/h4c/a20d/pool_ablation_note/s1/        # 等权/非空/物量/α=.5
  pool_ablation.json, pool_paired.json
results/d2v_e1_e3/h4c/a20d/pool_ablation_note/s2/        # seed 1 复现
results/d2v_e1_e3/h4c/a20d/pool_ablation_note2/s1/       # α 曲线（含 α=2）
results/d2v_e1_e3/h4c/a20d/pool_ablation_placebo/s1/     # 打乱窗口权重的安慰剂
data/processed/h4c_a20d_window_notes.parquet             # 可重建
~~~

复现：

~~~bash
# 1) 逐窗口 note 数（CPU 约 3.5 min，单进程；沙箱不允许多进程信号量）
python scripts/build_window_note_counts.py \
  --split-table data/processed/step1_h4c_s1.parquet \
  --out data/processed/h4c_a20d_window_notes.parquet --workers 1

# 2) 主 A/B：当前 frame 加权 vs 物量加权（每池约 2 min CPU）
python scripts/probe_pool_ablation.py \
  --window-cache data/processed/h4c_a20d_window_vectors \
  --split-table data/processed/step1_h4c_s1.parquet \
  --rest-windows data/processed/h4c_a20d_window_notes.parquet \
  --out-dir results/d2v_e1_e3/h4c/a20d/pool_ablation_frame/s1 \
  --pools meanl2,frameweight,frameweightl2,noteweight,noteweightl2 \
  --fit-pairs 4000000 --lam 1e-3 --seed 0

# 3) 配对 bootstrap（player + chart cluster）
python scripts/pool_ablation_compare.py \
  --pool-json results/d2v_e1_e3/h4c/a20d/pool_ablation_frame/s1/pool_ablation.json \
  --d-dir results/d2v_e1_e3/h4c/a20d/pool_ablation_frame/s1 \
  --split-table data/processed/step1_h4c_s1.parquet \
  --reference frameweightl2 \
  --pairs noteweightl2:frameweightl2,noteweight:frameweight,frameweightl2:meanl2 \
  --bootstrap 2000 --out results/d2v_e1_e3/h4c/a20d/pool_ablation_frame/s1/pool_paired.json

# 4) 安慰剂：同权重多重集，在每张图的活跃窗口间打乱
python scripts/probe_pool_ablation.py \
  --window-cache data/processed/h4c_a20d_window_vectors \
  --split-table data/processed/step1_h4c_s1.parquet \
  --rest-windows data/processed/h4c_a20d_window_notes.parquet \
  --out-dir results/d2v_e1_e3/h4c/a20d/pool_ablation_placebo/s1 \
  --pools meanl2,noteweightl2,shufflenotel2 \
  --fit-pairs 4000000 --lam 1e-3 --seed 0
~~~

## 8. 下一步

1. **E1 端到端**：在 `scripts/step2_chart_encoder.py` 加 `--pool note`，把
   `ChartCache` 的逐窗口 note 数传进 `encode()`；用与 D 臂相同的 1M/2M pair views
   重训，比较 H4 test NLL。这是判断“收益是否留在行为微调模型上”的关键。
2. **窗口内 note 加权**：把 frame mean 也换成按 onset/frame 的物量权重，需要改
   `encode()` 并重编码。
3. **更多协议**：P2、randommerge、5 个划分种子，确认不是 H4c s1 特有。
4. **LN 判定敏感性**：\(n_{m,w}+\text{hold tails}\) 权重。
5. 若端到端成立，再与 external 校准叠加，并检查是否改变 DCR + external 的排序。
