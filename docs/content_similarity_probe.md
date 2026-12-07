# Core-state cosine 是否体现内容/难度相似（E1–E3）

2026-12-02 · 远端 CPU 实验 · H4c P4 s1 test · a20d core states

**一句话**：cos(h_i,h_j) 是一个不错的 **content similarity**（E1 rho +0.48，retrieval precision@5 0.78 vs 0.25），也含有一个**真实但不大**的 difficulty 信号（同 density 下同难度 vs 不同难度的 cosine 差约 +0.10，10/10 个 density bin 同向；控制 density/position/length/content 后 partial rho：Sunny −0.23、MinaCalc −0.12）。raw rho −0.48 会高估难度信号，因为 density 和 embedding anisotropy 占了大头；作 difficulty consistency 时应使用 whitened/residualized cosine 或同 density 的 matched pairs。

---

## 1. 设置

| 项 | 值 |
|---|---|
| 数据 | h4c_a20d_core_states test，30-token core + 左右 halo，512d |
| 图 / core | **200** 图 / **2,400** core（每图按时间分 12 层抽 1 个 core） |
| pair | **59,714**（within 10,000；cross 49,714） |
| 难度参照 | Sunny 原始局部曲线；MinaCalc-approx 0.5 s 区间分（aggregate_rows） |
| 描述子 | core-index：density、hold_frac、n_per_obj、position；.osu：density、hold、4 键分布、chord、jack、interval mean/std、hand balance |
| bootstrap | chart-cluster，1,000 次，95% percentile CI |
| 脚本 | [probe_content_similarity.py](../scripts/probe_content_similarity.py) |
| 结果 | [summary.json](../results/d2v_e1_e3/h4c/a20d/local_diag/content_similarity_full/summary.json)、[pairs.parquet](../results/d2v_e1_e3/h4c/a20d/local_diag/content_similarity_full/pairs.parquet)、[cores.parquet](../results/d2v_e1_e3/h4c/a20d/local_diag/content_similarity_full/cores.parquet) |
| 远端 | /data/wenhao/DCR/results/d2v_e1_e3/h4c/a20d/local_diag/content_similarity_full/（run.log 记录 ELAPSED 50.30 s） |

**口径**：cos_h = cosine(h_i,h_j)；cos_desc = cosine(标准化描述子向量)；dsun = |Sunny_i − Sunny_j|；dmina = |MinaCalc_i − MinaCalc_j|；ddensity = |density_i − density_j|；dpos = |position_i − position_j|；dlen = |chart_len_i − chart_len_j|。相关均为 Spearman；partial 为 rank residual 后的 Pearson。

---

## 2. E1：cosine 是否体现 content？

| 相关 | rho | 95% CI |
|---|---:|---|
| cos_h vs cos_desc（all） | **+0.476** | [+0.466, +0.527] |
| within-chart | **+0.558** | [+0.523, +0.594] |
| cross-chart | **+0.416** | [+0.382, +0.451] |
| retrieval precision@5 | **0.781** | random 0.25 |

- cos_h 和手工描述子的相关是稳定的中等正相关；top-5 h 邻居有 78% 落在描述子相似度的 top quartile（随机 25%）。
- 说明 h 的 cosine **确实反映了一部分可解释的局部内容**（density、hold、键位、chord/jack 等）。
- 但描述子本身不是 ground truth：它含 density/position，且手工设计可能漏掉 pattern 语义；0.48 也说明 h 还有相当一部分方差不由这些描述子解释。

---

## 3. E2：cosine 是否体现 difficulty？

### 3.1 raw 与 partial

| 目标 | raw rho | 95% CI | partial rho（控制 density+pos+len+cos_desc） |
|---|---:|---|---:|
| dsun | **−0.485** | [−0.535, −0.467] | **−0.228** |
| dmina | **−0.461** | [−0.506, −0.442] | **−0.116** |

raw 是“cosine 高 → 难度差小”，方向正确且稳定；但控制 content/density/position/length 后，唯一 difficulty 信号降到 **−0.23（Sunny）/ −0.12（MinaCalc）**。

### 3.2 控制变量分解（Sunny / MinaCalc）

| 控制 | dsun partial | dmina partial |
|---|---:|---:|
| 无 | −0.485 | −0.461 |
| density | −0.244 | −0.160 |
| + position + length | −0.236 | −0.153 |
| + cos_desc | **−0.228** | **−0.116** |

- 大部分 raw 信号由 **density** 解释；position/length 只再解释一点；手工描述子 cosine 再解释一点。
- 对比：cos_desc 自己的 difficulty 信号在控制 density/pos/len 后只有 **−0.054（Sunny）/ −0.130（MinaCalc）**。也就是说，h 的 difficulty 信号**不完全是这些手工描述子**；它含有一部分描述子没捕捉到的难度结构。

### 3.3 matched pairs（最干净的证据）

**同 density bin，比较 difficulty 差值的下/上四分位**：

| den_bin | n | 同难度（dsun 低）cos | 不同难度（dsun 高）cos | gap |
|---:|---:|---:|---:|---:|
| 0 | 8,660 | 0.732 | 0.612 | +0.120 |
| 1 | 5,290 | 0.715 | 0.587 | +0.129 |
| 2 | 7,182 | 0.687 | 0.593 | +0.094 |
| 3 | 6,710 | 0.681 | 0.587 | +0.094 |
| 4 | 3,768 | 0.643 | 0.572 | +0.071 |
| 5 | 4,361 | 0.636 | 0.547 | +0.088 |
| 6 | 8,732 | 0.601 | 0.509 | +0.092 |
| 7 | 4,809 | 0.557 | 0.465 | +0.092 |
| 8 | 4,234 | 0.516 | 0.427 | +0.089 |
| 9 | 5,968 | 0.462 | 0.303 | +0.159 |

平均 gap **+0.103**，**10/10 个 density bin 同向**。即：在相同 density 下，同难度 core 的 cosine 更高。

**同 difficulty bin，比较 density 差值的下/上四分位**：

| sun_bin | n | 同 density（ddensity 低）cos | 不同 density（ddensity 高）cos | gap |
|---:|---:|---:|---:|---:|
| 0 | 5,972 | 0.734 | 0.629 | +0.105 |
| 1 | 5,971 | 0.709 | 0.629 | +0.080 |
| 2 | 5,971 | 0.690 | 0.598 | +0.092 |
| 3 | 5,972 | 0.664 | 0.596 | +0.068 |
| 4 | 5,971 | 0.644 | 0.584 | +0.059 |
| 5 | 5,971 | 0.625 | 0.551 | +0.073 |
| 6 | 5,972 | 0.602 | 0.526 | +0.076 |
| 7 | 5,971 | 0.564 | 0.496 | +0.069 |
| 8 | 5,971 | 0.527 | 0.445 | +0.082 |
| 9 | 5,972 | 0.454 | 0.321 | +0.134 |

平均 gap **+0.084**，**10/10 个 difficulty bin 同向**。即：在相同难度下，同 density 的 cosine 更高。

**结论**：cosine 同时编码 content/density 和 difficulty；两者纠缠，但 **difficulty 在固定 density 下仍有 ~0.10 cosine 的独立信号**。

---

## 4. E3：confound 分析

| 分层 | rho（cos_h vs dsun） | 95% CI |
|---|---:|---|
| within-chart | −0.497 | [−0.535, −0.461] |
| cross-chart | −0.437 | [−0.476, −0.396] |
| short charts | −0.525 | [−0.562, −0.496] |
| mid charts | −0.422 | [−0.461, −0.382] |
| long charts | −0.457 | [−0.510, −0.407] |
| **PCA-whitened** | **−0.192** | [−0.246, −0.210] |
| same-chart mean cos | **0.717** | cross 0.564 |

- 不是单一 length 段驱动；三个 length 分层都负。
- cross-chart 仍然负（−0.437），说明不只是 chart identity/style。
- 但 same-chart 的平均 cosine 0.717 明显高于 cross 0.564；谱内位置/风格带来共享分量，within-chart 的 raw 相关会偏高。
- **PCA-whitened 后只剩 −0.192**，和 partial（−0.228）接近。说明 raw cosine 的 −0.48 有很大一部分来自 embedding 的**低秩/各向异性**（少数主方向主导 cosine），不是纯粹的难度语义。作 difficulty consistency 时，raw cosine 会过度惩罚/奖励。

---

## 5. 判读与建议

### 能说

1. **cosine 是 content similarity 的可用 proxy**：E1 +0.476，retrieval 0.78 vs 0.25。
2. **cosine 也含 difficulty 信号，但不大**：同 density 下 gap +0.10（10/10 bin 同向）；控制 content 后 partial −0.23（Sunny）/ −0.12（MinaCalc）。
3. **raw cosine 会高估 difficulty 信号**：density 是第一大 confound；PCA anisotropy 是第二大；whitened/partial 后只剩 ~0.2。
4. **Sunny 和 MinaCalc 不完全一致**：h 对 Sunny 的 partial 更强（−0.23 vs −0.12）；MinaCalc-approx 可能噪声更大或测量不同维度。不要只用一个算法下结论。

### 不能说

- 不能说 cosine 是纯 difficulty similarity；它明显也编码 density/content。
- 不能说手工描述子就是 ground truth；它们只解释了一部分，且自己的 difficulty 信号在控制 density 后很弱。
- 不能把 200 图 test 的结果外推到 train/其他 split；也不能把 MinaCalc-approx 当真实 MSD。
- 不能从观测相关推因果；受控编辑（同 pattern 改 BPM/SV、同 density 改键位）还没做。

### 对 d_i 训练的建议

- **content consistency**：可以用 raw cos_h，权重小；它确实反映内容。
- **difficulty consistency**：不要用 raw cos_h 直接当难度相似度。优先用：
  1. **PCA-whitened cosine**（或至少去掉前几个主方向）；
  2. **residualized cosine**：控制 density/position/length/描述子；
  3. **同 density 的 matched pairs**：只约束同 density 下、teacher 难度差大的 pair 的 cosine 更低；
  4. 权重从很小开始（如 0.01），在 val 上看 chart NLL 和 local fidelity；不要为了 consistency 牺牲 chart NLL。
- 如果要做 difficulty consistency，Sunny 比 MinaCalc-approx 更稳；但两者都只是算法参照，不是玩家局部真值。

---

## 6. 局限

- 200 图 / 2,400 core，单 split（test）；没有 train/val 复现。
- MinaCalc 用的是 backend="approx"，不是 C++ 真实 MSD；它的 interval 是 0.5 s，core 是 0.6 s，映射有误差。
- Sunny 是平滑后的局部曲线，不是玩家逐段表现。
- 描述子是手工设计的 proxy；可能漏掉 pattern 语义，也可能和 h 共享 density 这个 confound。
- 没有受控编辑；matched pairs 只是观测匹配，不是因果干预。
- PCA whitening 用 64 维；不同维数可能改变结果。
- 采样按时间分层、每图 12 core；更密的采样可能改变 CI，但 1,000 次 chart bootstrap 已给出稳定区间。

---

## 7. 复现

远端（/data/wenhao/DCR，.venv）：

~~~bash
.venv/bin/python scripts/probe_content_similarity.py   --core-cache data/processed/h4c_a20d_core_states --split test   --sunny results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/sunny_curves_test.jsonl   --core-scores results/d2v_e1_e3/h4c/a20d/history_core_scores/s1/core_test_e2.parquet   --window-notes data/processed/h4c_a20d_window_notes.parquet   --osu-dir data/osu_cache --minacalc   --max-charts 200 --cores-per-chart 12 --n-cross-pairs 50000 --n-boot 1000   --out-dir results/d2v_e1_e3/h4c/a20d/local_diag/content_similarity_full
~~~

本地产物已回传：
[results/d2v_e1_e3/h4c/a20d/local_diag/content_similarity_full/](../results/d2v_e1_e3/h4c/a20d/local_diag/content_similarity_full/)。

---

## 8. 下一步

1. 在 train/val 上复现同一套 E1–E3，确认不是 test split 特例。
2. 用 **PCA-whitened / residualized cosine** 作为 difficulty consistency 的输入，在 probe_history_core.py 的 d+s 上加小权重正则，比较 chart NLL 与 local fidelity。
3. 只对 **同 density 的 matched pairs** 做 difficulty consistency，避免 density confound。
4. 如果还要更干净的因果结论，做受控编辑：同 pattern 改 BPM/SV、同 density 改键位，重新编码后测 cosine。
5. 把 MinaCalc 换成真实 MSD（C++ 导出器）再复测；当前 approx 只作参考。
