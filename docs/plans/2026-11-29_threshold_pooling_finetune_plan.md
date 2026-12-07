# 达标聚合（threshold pooling）实验验证计划

**日期** 2026-11-29。**状态** 实现计划，待执行。

> 设计来源：[2026-11-29_accuracy_threshold_pooling.md](2026-11-29_accuracy_threshold_pooling.md)（下称"设计"）。
> 协议：rank-v1（[docs/rank_protocol.md](../rank_protocol.md)），H4c **full P4 s1**（`step1_h4c_s1.parquet`）。
> 本计划验证**固定共享斜率消融**。在 **a20d 预训练**权重上微调 encoder，比较物量均值与固定 $c$ 的达标聚合。
> 主读出从每个 token 的 encoder 隐藏状态预测 $d_i$。本轮固定共享 $c$，斜率分支的后续训练见[主设计](2026-11-29_accuracy_threshold_pooling.md)。
> 冻结探针拟合与端到端微调都使用 **384 秒以内的完整训练谱**。先按 `n_frames <= 38400` 筛选训练谱，再从剩余记录构造同玩家比较。每次前向覆盖被采样谱的所有计分窗，达标臂每谱求一次 $x$。

---

## 0. 一句话

三级验证，不要跳级：

1. **算子**（CPU，分钟级）：闭式解 + 单测，数学已验证（本节 §2 给出复现）。
2. **冻结探针**：用冻结 a20d 一次提取计分 token 的隐藏状态，在缓存上拟合线性局部头，
   从 val 选择 $\delta$、$\lambda$ 和微调初始化。提取覆盖完整 val/test 谱，含超长谱的尾窗。
3. **微调**（HPC A800）：使用完整的 16 秒非重叠窗。**达标聚合与判定数加权均值各跑 300k 次比较**，
   匹配局部头、预算和训练数据。用 val 的配对 NLL 差及学习曲线决定是否续到 1M。重叠历史单独验证。

---

## 1. 已有数字与先验

### 1.1 基线（H4c s1，$\beta$ 在 val 定、test 冻结）

探针行（`meanl2`/`noteweightl2`/`max`/`top2`/`top3`）是
`scripts/probe_pool_ablation.py` 自算的 4M 拟合对数字，与 `Linear`/C/D 的官方表（`rank_metric_suite.py`；`Linear` 的头用全量 36.9M 比较拟合）
**不是一套拟合**，不能逐位对比；Stage A 只和探针行比。

| 方法 | pair NLL | 说明 |
|---|---:|---|
| `Linear`（冻结 a20d 24 窗 content + 线性头） | 0.580081 | 冻结内容基线 |
| 冻结探针 `meanl2` | 0.581463 | 4M 拟合对，与上一行同源不同拟合规模 |
| 冻结探针 `noteweightl2` | 0.574732 | 设计 §动机 的主对照 |
| 冻结探针 `max`（最难窗） | 0.584186 | **$\delta\to0$ 极限** |
| 冻结探针 `top2` / `top3` | 0.601475 / 0.610331 | top-2/3 竟比 max 更差，怀疑拟合未收敛 |
| C（a20d + rank，1M，mean-pool + MLP） | 0.57233 | 微调参照（rank 头） |
| D（a20d + 标量教师，1M） | 0.56852 | 当前最好的干净臂 |
| T_conv（随机初始化，1M） | 0.56849 | 与 D 并列 |
| 冻结 mean + 线性凸解 vs 同特征 SGD MLP | 0.58171 vs 0.58953 | **SGD 头自带 −0.0078 的手工劣势** |

两个直接后果：

- **$\delta\to0$ 是 max 池化（0.5842，比 mean 差），$\delta\to\infty$ 收敛到判定数加权均值
  （≈ `noteweight` 的排序，0.5747）。达标聚合在两者之间，冻结档的**先验并不乐观**；若扫出来全程差于 `noteweightl2`，
  那是预期内的（设计的主张是"梯度稀疏化让**学习**更省"，不是"冻结读出更好"）。
- 冻结探针用线性局部头和相同的 L-BFGS 拟合设置，统一比较头部结构与训练预算。达标聚合的 BT 目标可能非凸，见 §4.2。

### 1.2 窗口与判定数（本地实测，2026-11-29）

用 `data/processed/h4c_a20d_window_notes.parquet` 和窗口缓存统计原始覆盖，以下是训练时长筛选前的分布：

| split | 图 | 用到的窗 | 窗/图（mean/median/max） | 有判定窗占比 | 每窗判定数 p10/p50/p90/p99 |
|---|---:|---:|---|---:|---|
| train | 13,575 | 133,002 | 9.80 / 8 / 24 | 99.1% | 51 / 146 / 271 / 387 |
| val | 1,534 | 15,077 | 9.83 / 8 / 24 | 99.2% | — |
| test | 1,362 | 15,729 | 11.55 / 10 / 24 | 99.0% | — |

384 秒筛选后，缓存覆盖的 train 保留 **13,358 张谱、127,794 个 16 秒窗、507,227 条记录**，可构造 **32,209,743** 个同玩家比较。筛选排除了 217 张谱及其 38,949 条训练记录。 [筛选及工作量统计](2026-11-29_accuracy_threshold_pooling.md#微调窗口数与计算开销)

约 99% 的窗口内有判定，这是窗口覆盖统计。逐 token 读出按两个量分别记账。$p_i=0$ 的 token 只提供上下文，$p_i>0$ 且 $d_i<x$ 的 token 计入预算并收到零直接难度梯度。

### 1.3 窗口级 $\delta=\varepsilon/c$ 历史标定

拿现成的 `w_noteweight.npy`（$\|w\|=2.13$）作用在逐窗 z-score 后的窗口向量上，
按设计的闭式解算 $x$，统计活跃集合：

| $\delta$ | 0.01 | 0.02 | **0.035** | 0.05 | 0.10 | 0.20 |
|---|---:|---:|---:|---:|---:|---:|
| val 活跃窗占比 | 17% | 21% | **27%** | 32% | 46% | 64% |
| val 活跃判定占比 | 18% | 22% | **29%** | 34% | 50% | 68% |
| test 活跃窗占比 | 14% | 17% | **21%** | 25% | 36% | 52% |

逐窗 $d_i$ 的全局 std ≈ 0.87（val）/ 1.22（test），图内 spread（max−min）中位数 1.33 / 1.91。
所以：

- 固定斜率对照的 $\varepsilon=0.035,\ c=1$（即 $\delta=0.035$）落在"约 1/4 窗活跃"的工作点；
- $\delta$ 的可扫区间约 $[0.01,0.2]$（活跃 15%–65%）；$\delta\gtrsim1$ 才是"全窗活跃 = 判定数均值 − $\delta$"，
  可作为实现的**极限测试**；
- 极限测试要用**远超图内 spread** 的 $\delta$（如 10）：此时全图活跃，
  $x=\text{notemean}-\delta$，排序必须与 `noteweight` 逐位相同（只作实现校验，不进表）。

> 固定斜率对照用 $\delta=\varepsilon/c$ 表示当前 $d_i$ 坐标中的预算。上表依赖窗口均值向量和旧读出。逐 token 重拟合后，在 train/val 重新统计分数尺度、活跃 token 和活跃判定比例，再决定起始 $c_0$。 [初始化与分阶段训练](2026-11-29_accuracy_threshold_pooling.md#初始化与分阶段训练)

---

## 2. 算子（已本地验证）

闭式解（设计 §达标条件与闭式解）：

$$
x=\max_{k:\,W_k>0}\frac{S_k-\varepsilon P}{W_k},\qquad
w_i=p_ic_i,\ \ W_k=\textstyle\sum_{j\le k}w_{(j)},\ S_k=\sum_{j\le k}w_{(j)}d_{(j)}
$$

（$d$ 降序）。本地用 2,000 组随机 $(d,p,\varepsilon)$ 与二分对拍，
**max 误差 1.8e-15**；并逐位复现设计里的三个例子：
单窗 900 判定 $d=1$ → $x=0.965$；加 100 个 $d=0.2$ 的水段 → 0.96111；加 200 个 → 0.95722。

实现要点（写进代码注释与单测）：

1. **全程 FP32**。训练在 bf16 autocast 下，$p_id_i$ 可达 $400\times3$，bf16 的 cumsum 误差约 1
   在分母 $P\sim10^3$ 上约 1e-3 —— 与 $\delta=0.035$ 同量级，会直接把门槛算歪。
   算子内部 `.float()` + `with torch.autocast(enabled=False)`。
2. `torch.sort(..., descending=True, stable=True)`；`cumsum` 后除 `max(W_k, eps)` 并屏蔽 $W_k=0$。
3. $P=0$（整谱无判定，本数据集 0 例，但要防）→ 标记无效，返回 0 并置 mask。
4. 梯度直接交给 autograd（sort/gather/cumsum/max 都支持）；kink 处取次梯度，够用。
   单测要和解析式对拍：$\partial x/\partial d_i=p_i\mathbf 1_{d_i>x}/Z$，$Z=\sum_{i\in A}p_i$。
5. 算子通式支持 $\ell_i=c_i(d_i-x)_+$。本计划的固定斜率消融直接用 $\delta=\varepsilon/c$。
   后续启用斜率分支时，可将每窗的斜率广播给该窗的计分 token。

---

## 3. 计分 token 与判定数

- 窗口的最后一层输出有最多 800 个 50 Hz token。对有效 token 共享 `nn.Linear(dim, 1)`，在窗口内用已编码的上下文得到逐位置 $d_i$。
- 一个 tap 或 LN 按 **onset** 归入计分半开区间。沿用现有事件索引，将相对输入起点的 100 Hz 帧索引用整数除以 2 转为 50 Hz token 索引。重叠方案只给当前计分区间分配判定，历史区间仅参与编码。多个对象落在同一 token 时，$p_i$ 记为对象数并共用该 token 的 $d_i$。零判定 token 可以在读出后掩掉，也可以仅 gather 带判定的表示再过共享线性头。 [事件索引实现](../../scripts/step2_chart_encoder.py#L434-L455)
- **评测（2026-11-29 定）**：正式 val/test 覆盖整谱；超过 384 秒的谱按连续 384 秒块（每块至多 24 个 16 秒窗）
  切成虚拟谱，每块单独求 $x_c$，原谱标量取块内判定数加权平均 $\sum_c P_c x_c/\sum_c P_c$，
  $P_c=\sum_{i\in c}p_i$。逐 token 重新提取覆盖从块 0 到曲尾的全部计分窗，包含旧缓存缺失的
  val 25 张谱的 250 个尾窗和 test 39 张谱的 398 个尾窗。$P_c=0$ 的块权重为零并跳过。
- **训练**：按 384 秒筛选后，每批仍采样玩家和谱面；训练不分块，超长谱的所有记录排除。
  每张入批谱使用全部非重叠计分窗，收齐各窗的计分 token 后求一次 $x$。
- 已知小偏差（记录，不修）：`build_window` 的高斯核半径 ±3 帧会让窗边界附近的内容轻微跨界，
  但计数是严格的半开区间。$\delta$ 的语义不受影响。

---

## 4. 实现清单

### 4.1 `dcr/threshold_pool.py`（新，算子本体，无依赖）

```python
def threshold_pool(d, p, valid, delta, c=None):
    """d,p,valid: (C,K) scoring tokens. Return chart scores and token mask."""
```
- 纯函数 + 一个 `@torch.no_grad` 的 diagnostics 版本（active_token_frac、active_win_frac、active_note_frac、
  全活跃图占比、$x$ 与判定数加权均值的差）。
- 不引 `step2_*`，便于单测与被训练/评测两边复用。

### 4.2 `scripts/probe_threshold_pool.py`（新，冻结探针）

复用 `scripts/probe_pool_ablation.py` 的 `sample_pairs`。缓存逐 token 版本的均值前隐藏状态，保存有判定的 token、所属谱和窗口、判定数。旧窗口均值缓存作为历史对照。训练部分按 512 维 16-bit 保存时的向量上界约 18.9 GB，另计索引及 val/test。先把训练记录按整谱时长筛到 384 秒以内，再抽取约 4M 拟合对，所有对照复用这些训练比较、正则和 val/test pair 集。打分器为

```
scorer(w) = x( H_token @ w , p_token , valid , delta )
```
- 特征：复用冻结 encoder 的最终 token 状态，两臂用一致的特征预处理，若标准化则仅用 train 统计；
- 局部头：$d_i=w^\top h_i+b$，$i$ 为计分 token。整谱平移对 BT 分差抵消，$b$ 可置 0；
- 拟合：L-BFGS + 解析/自动梯度；$x(w)$ 是固定族仿射函数的 max ⇒ **对 $w$ 凸**，
  但 BT 损失是"凸得分的差"，非凸，与 `max` 池同性质，用同样 300 iter 的 L-BFGS；
- 输出与 `pool_ablation.json` **同构**（`pools.<name>.{fit_obj,beta,val_nll,test_nll,w_norm,sec}`）
  + `w_<name>.npy` + `d_<name>_test.parquet`，这样
  `scripts/pool_ablation_compare.py` 可以直接算玩家簇配对 $\Delta$ 与 CI，零改动；
- 名称：`tp_d010, tp_d020, tp_d035, tp_d050, tp_d100, tp_d200, tp_d1000`（$\delta$ 网格）
  + `tp_limit`（$\delta=10$，只验证"全活跃 = 判定数均值"的极限，不进对比表）。

**成本**：先实测冻结 token 特征的提取和一次 CPU 拟合，再决定 $\delta$ 网格预算。窗口级探针的 CPU 时间作为历史参照。

### 4.3 `scripts/step2_threshold_pool.py`（新，微调 + score-only）

不复用 `step2_cross_window.py`（那是跨窗 Transformer 的地盘，别再加分支），
但**复用 `step2_chart_encoder` 的组件**：`ChartCache`、逐位置事件索引、`pair_targets`、
`sample_rows`、`val_nll`、`snapshot_state/atomic_torch_save`、导出目录布局
（`d_val.parquet`/`d_test.parquet`/`score_metrics.json`），保证下游脚本零改动。

新增开关：

| 参数 | 默认 | 含义 |
|---|---|---|
| `--aggregator` | `threshold` | `threshold`｜`notemean`（同局部头的对照，$\sum p_id_i/\sum p_i$）｜`framemean`（复刻 `encode` 的旧聚合，用于对齐 C） |
| `--local-head` | `linear` | 对每个计分 token 独立应用共享头 $w^\top h_i+b$ |
| `--budget-delta` | val 选定 | $\delta=\varepsilon/c$，按逐 token 的读出尺度标定 |
| `--init-local` | `None` | 从 `probe_threshold_pool` 的 `w_*.npy` 初始化 |
| `--window-notes` | `data/processed/h4c_a20d_window_notes.parquet` | 窗口级计数校验，逐 token 计数从谱面对象位置构建 |
| `--train-window-sampling` | `all` | 主对照用合格谱的全部计分窗，包括实际参与整谱求根的窗 |
| `--diag-every` | 50 | 写 `threshold_diag.jsonl`，记录活跃 token、活跃窗和活跃判定占比，以及 $x-$notemean 分布 |

两臂从同一 a20d 预训练 checkpoint 开始，`--freeze topk --unfreeze-blocks 4`，BF16，encoder LR `5e-5`，
head LR `5e-4`。沿用每批 4 个玩家段、各至多 6 张谱的采样配方和相同的训练比较。每臂先跑
`--pair-views 300000`，保存 300k 模型评分和可续训 checkpoint。保存 optimizer、step/pair-view 计数、采样和
dropout 随机状态，以及启用时的调度器状态。继续时通过 `--resume` 从 300k 状态恢复，累计目标设为 1M。
旧版用于评分的只存权重快照可作为初始化来源。

显存受限时，TP 可先分块前向整谱求 $x$ 和 BT 上游梯度，再重算所有包含活跃 token 的完整窗口，
只从活跃 token 的局部读出回传。保留首次求解的完整分母和活跃集合，让重算的局部输出与首次一致，包含 dropout 状态。
全窗均值对照按全窗梯度训练，可用分块重算控制显存。
比较两种实现的峰值显存、pair views/s 和梯度，确认能在可用显存内装下同一批比较。

score-only 额外支持 **eval 时覆盖 $\delta$**（训练 $\delta$ 与评测 $\delta$ 解耦）：
一次训练 → 在 val 上扫 $\delta$ 冻结 → test 只评一次。这与 $\beta$ 在 val 定的协议同构，
报告里必须写明"$\delta$ 在 val 定"。

### 4.4 `scripts/test_threshold_pool.py`（新，单测）

对照设计 §P4 第 1 条逐条覆盖：

1. 单个计分 token：$x=d_1-\delta$；
2. 无判定 token：追加 $p=0$ 的位置，$x$ 不变；
3. 少量/较多水段：单调下降（复现 0.965 / 0.96111 / 0.95722）；
4. $d_i<x$ 的计分 token：$\partial x/\partial d_i=0$；
5. 活跃 token 梯度和：$\sum_{i\in A}\partial x/\partial d_i=1$；
6. $\delta\to$ 大：排序与 `noteweight` 逐位相同（$x=\text{notemean}-\delta$）；
7. $\delta=0$：$x=\max_i d_i$；
8. 随机样例 vs 二分：$|x-x_{\rm bisect}|<1e-9$（FP64）/ $<1e-5$（FP32）；
9. bf16 输入不得走 bf16 cumsum：bf16 入口 vs FP32 入口误差 $<10^{-6}$ 相对；
10. 有限差分 vs autograd（$\partial x/\partial d$、$\partial x/\partial w$）；
11. padding/$W_k=0$ 的安全分母；$P=0$ 图被标记无效而不是 NaN；
12. 确定性：同输入两次前向逐位相同（`stable=True`）。
13. 在数值一致的重算条件下核对全窗反传与仅重算全部活跃窗，比较同一批的 $x$、BT loss 和梯度。对折点之外的随机案例进行梯度对拍。
14. 对比分段续训与连续运行的采样序列和计数，核对恢复 optimizer 和随机状态后的下一步。
15. 核对先线性读出后 gather 与先 gather 后线性读出一致。同一个 token 有 $p_i$ 个判定时，核对按 $p_i$ 加权和复制该分数 $p_i$ 次的门槛一致。

### 4.5 $p_i$ 与覆盖率的一致性 QA

- 训练配对前核对所有选中谱 `n_frames <= 38400`，全窗臂每谱的计分窗数等于完整谱窗数，且判定数之和等于全谱判定数。
- 对 val 1,534 谱与 test 1,362 谱逐谱校验完整窗口覆盖，$\sum_i p_i$ 等于全谱判定数。与旧 24 窗缓存重合的计分段应逐窗一致。
- 长谱分块：每块至多 24 窗，块边界与 16 秒窗对齐，$\sum_c P_c$ 等于全谱判定数。块 0 将 $p_i$ 加总到窗口后与旧缓存核对，块 1 起与重新解析的 onset 计数核对。
- 抽 200 张训练谱核对按事件计算的判定数与缓存表，检查半开区间的起止边界。

---

## 5. 实验矩阵

### 5.1 Stage A：冻结探针（本地 CPU，先做）

| 名称 | 聚合 | 说明 |
|---|---|---|
| `tp_d{010,...,1000}` | 达标聚合 | $\delta$ 网格，$\lambda=10^{-3}$ 与 $10^{-2}$ 两档 |
| `noteweight` | $\sum p_id_i/\sum p_i$ | 与 TP 使用同一份 token 状态、线性读出形式和训练比较 |
| `noteweightl2` / `max` / `meanl2` | 历史参考 | 原全量训练数字单列，直接比较时在 384 秒以内训练数据上重拟合 |

`noteweight` 对分块不变（块内均值再按 $P_c$ 加权 = 全谱均值），所以 G1 的单因素对照在分块规则下仍然成立；`max`/`meanl2` 作为历史参考仍按 24 窗缓存评测，与 TP 的全谱分块直接比较时需注明覆盖差异。

判读：$\delta$ 曲线在 val 上的最优点、活跃占比、与 `noteweight` 的配对 $\Delta$。
**Stage A 不能证伪设计的主假设**（冻结头测不出"梯度筛选对学习的作用"），
它的作用是：算子端到端跑通、定 $\delta$ 区间、给 Stage B 初始化、防止"算错了还去烧 GPU"。

### 5.2 Stage B：微调（HPC）

从 `step1_h4c_s1.parquet` 筛出同一批 384 秒以内的训练谱，用同一 a20d checkpoint 开始。
两臂都用每张入批谱的全部 16 秒非重叠窗，达标臂每谱只解一次 $x$。先短跑检查峰值显存和 pair views/s，
再按相同批次和初始化跑到 300k 次比较。

| 臂 | 聚合 | 局部头 | 初始化 | 作用 |
|---|---|---|---|---|
| **TP** | threshold，全谱 $x$ | 逐 token 线性头 | Stage A 同一 $w$ | 主臂 |
| **TPm** | notemean，整谱计分 token | 逐 token 线性头 | Stage A 同一 $w$ | 聚合对照 |
| TP_mlp | threshold | 逐 token MLP | 随机 | 头部容量消融（可选） |
| C / D | framemean | mlp | 随机 | 已有参照（0.57233 / 0.56852） |

默认 encoder LR `5e-5`、head LR `5e-4`。在 300k 点保存两臂的可续训状态，在 val 上检查配对 pair NLL 差、
近段学习曲线和活跃判定占比。达标臂有收益且曲线仍下降时，两臂从各自 checkpoint 续到累计 1M 次比较。
如果曲线稳定但起步慢，可以冻结预算、配对采样和 head LR，单独用 encoder LR `7.5e-5` 跑短对照。
选定预算和超参后用 test 报告结果。

按旧 C/D 的 A800 吞吐和当前窗数外推，非重叠全窗每臂的 300k/1M 训练约需 **1.6–1.8 / 5.4–6.0 GPU 小时**。
300k 两臂合计约 **3.2–3.6 GPU 小时**。重叠历史单独做消融，其 300k/1M 每臂约 **3.2–3.5 / 10.6–11.8 GPU 小时**。
这些是相同配对批量和顶部 4 层微调假设下的 encoder 开销量级。计分 token 排序、特征提取和实际装批开销另测，再修订预算。 [工作量估算](2026-11-29_accuracy_threshold_pooling.md#微调窗口数与计算开销)

### 5.3 Stage C：评测与汇报（本地 CPU）

- `scripts/make_full_p4_scores.py` 风格并表（或新 `add_threshold_scores.py`：
  把 TP/TPm 两列并进 `results/unified/full_p4_s1/scores.parquet`，写 `threshold` 元数据，
  **不改主表已有的列**）；
- `scripts/rank_metric_suite.py --calib-split val --test-split test`：
  **pair / record / macro NLL + $\beta$(pair) + lw Spearman**。两臂用整谱覆盖和同一比较集合；
- **C/D 重评分**：TP/TPm 用分块规则后，C/D（以及可选的 framemean 臂）必须用同一分块 + 物量加权规则重评分，
  否则 G3 的覆盖不可比；预算不允许时，G3 明确标注为“TP 全谱分块 vs C 24 窗”的描述性对照。
- 配对：`scripts/rank_paired_delta.py`（玩家 `player_id_base` 簇 + 图双向簇 bootstrap，
  2000 次）报 TP vs TPm、TP vs C、TP vs D 的 $\Delta$ 与 95% CI；
- 子组：`scripts/cw_subgroups.py`（<60 s / ≥180 s / >384 s）+ **稀疏窗子组**
  （判据在 val 上定死后应用到 test，按设计 §§"1,362 张测试谱"的口径）；
- 诊断：$\delta$ 的 val 曲线、活跃 token/窗/判定占比、全活跃图比例、每步零读出梯度的计分 token 占比、
  train/val NLL 曲线、bad batch 计数、$\beta$ 随预算的漂移。

---

## 6. 命令（预演）

```bash
# --- Stage A：计分 token 缓存提取完成后拟合
python scripts/probe_threshold_pool.py \
  --token-cache data/processed/h4c_a20d_scoring_tokens \
  --window-notes data/processed/h4c_a20d_window_notes.parquet \
  --split-table data/processed/step1_h4c_s1.parquet \
  --deltas 0.01,0.02,0.035,0.05,0.1,0.2,1.0 \
  --lam 1e-3 --fit-pairs 4001284 --seed 0 \
  --out-dir results/d2v_e1_e3/h4c/a20d/threshold_probe/s1

python scripts/pool_ablation_compare.py \
  --pool-json results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/pool_ablation.json \
  --d-dir    results/d2v_e1_e3/h4c/a20d/threshold_probe/s1 \
  --split-table data/processed/step1_h4c_s1.parquet \
  --reference noteweight \
  --pairs tp_d035:noteweight,tp_d050:noteweight,tp_d100:noteweight,tp_d035:max \
  --bootstrap 2000 \
  --out results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/pool_paired.json

# --- Stage B：HPC（每臂 300k，全窗）
sbatch --export=ALL,ARM=TP,SEED=1,PAIR_VIEWS=300000 scripts/slurm/h4c_threshold.slurm
sbatch --export=ALL,ARM=TPm,SEED=1,PAIR_VIEWS=300000 scripts/slurm/h4c_threshold.slurm

# --- Stage C：本地（按 val 选定的预算导出，此处演示 300k）
python scripts/add_threshold_scores.py --budget 300k \
  --runs runs/d2v_e1_e3/h4c/a20d --out results/unified/full_p4_s1/scores.parquet
python scripts/rank_metric_suite.py \
  --split-table data/processed/step1_h4c_s1.parquet --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores.parquet \
  --out results/unified/full_p4_s1/metrics.json \
  --out-csv results/unified/full_p4_s1/metrics.csv
```

---

## 7. 判据

| 门 | 条件 | 动作 |
|---|---|---|
| G0 算子 | 单测全绿，闭式解 vs 二分 $<1e-9$，$\delta=10$（`tp_limit`）时与 `noteweight` 逐位一致 | 不过不进 Stage A |
| G1 冻结探针 | 在 val 选择起始 $\delta$，比对 `noteweight` 并记录活跃占比 | 结果异常时检查实现和数据覆盖 |
| G2 单因素 | 300k 时报告 val 上 TP 与 TPm 的配对 NLL 差和学习曲线。目标提升为 ≥0.002 pair NLL，辅以配对 CI 和 lw Spearman | 结合配对差和曲线决定是否续到 1M |
| G3 外部可比 | TP 比 C（0.57233）好 ≥0.002 且 lw 不低 | 主结论 |
| G4 诊断一致 | 跟踪活跃判定占比、全活跃图比例、$\beta$、bad batch 与训练吞吐 | 对照初始比例和学习曲线，检查是否集中到极少窗口或接近全活跃 |

**预期管理**：$\delta\to0$（max，0.5842）差于均值，$\delta\to\infty$ 收敛到 `noteweight`（0.5747），
所以冻结档大概率**落在两者之间**。真正的赌注在 G2：同样的局部头、同样的预算，
稀疏梯度能不能学到更好的整谱排序。

---

## 8. 风险

1. **尺度不可识别**（最重要）。纯 mean + 线性头时 $d\to s\,d$ 由 $\beta$ 完全吸收；
   达标聚合**不是**尺度等变的（$\delta P/P_k$ 项不随 $s$ 缩放），而 $s$ 只被 $\lambda\|w\|^2$ **软性影响**
   （正则不是约束，$s$ 是拟合+惩罚的副产物，不是设计量）。
   后果：$\delta$ 与 $\lambda$ 强耦合，val 上必须**联合**选；$c\equiv1$ 只能读作规范选择。若学出来的 $w$ 尺度漂移，
   $\delta$ 的语义会在训练中漂移 —— $\delta$ 只能在 score-only 阶段扫描，
   训练阶段要盯 $\|w\|$ 与活跃占比的轨迹。备选：训练时对 $d_i$ 做逐图标准化（把 $\delta$ 变成 $\sigma$ 单位）。
2. **计分覆盖**。训练样本只保留 384 秒以内的谱，val/test 的长谱完整评分。断言每个批次内的谱都统计了全部计分窗，
   每个判定恰好进入一个计分段，避免旧缓存的 24 窗上限进入正式评测。
3. **非光滑**。活跃集合翻转 → 梯度跳变。已有 `max/top2/top3` 在冻结档翻车的前科（0.584/0.601/0.610），
   说明 rank 类池化的优化比看起来难。
4. **bf16 cumsum**（§2 第 1 条）：实现错了会静默退化，靠单测 9 拦住。
5. **计分 token 的活跃范围**。$\delta$ 很小时门槛接近计分 token 的最大 $d_i$，很大时接近判定数均值加统一偏移。
   按新的 token 读出在 val 上测活跃比例和 rank-NLL。
6. **HPC 队列/共享卡**：`emergency_gpu` 上多作业共享会到 3× 步时，预算/计时只用
   `i64m1tga800ue`；1M 臂实测 6,919 s（D 臂，19,801 步，0.35 s/步）。
7. **更新预算**。先跑 300k，最多续到 1M 作首轮验证。更高学习率可以改变收敛速度，更新预算缩短后会看到更少的比较。

---

## 9. 交付物

- `dcr/threshold_pool.py`、`scripts/probe_threshold_pool.py`、`scripts/step2_threshold_pool.py`、
  `scripts/test_threshold_pool.py`、`scripts/slurm/h4c_threshold.slurm`、`scripts/add_threshold_scores.py`
- `results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/{pool_ablation.json,pool_paired.json,w_*.npy,d_*_test.parquet}`
- `runs/d2v_e1_e3/h4c/a20d/{1m,300k}/{TP,TPm}/s1/{last.pt,d_{val,test}.parquet,score_metrics.json,threshold_diag.jsonl}`
- `results/unified/full_p4_s1/{scores.parquet(+TP,TPm),metrics.json,metrics.csv}`
- `docs/threshold_pooling_results.md`：Stage A/B/C、G0–G4、$\delta$ 曲线、子组、成本、结论

---

## 10. 首轮范围与后续对照

**Q1 full 数据集范围。** 已定为 H4c P4 s1 中 384 秒以内的完整谱。按现有窗口缓存，保留 507,227 条训练记录和 32.21M 个可构造比较。训练抽样预算单独设定。

**Q2 GPU 预算。** 首轮 300k 次比较每臂约 1.6–1.8 GPU 小时，按 val 配对差和曲线决定是否续到 1M。用短跑实测修订估算。

**Q3 对照臂。** 首轮运行 TP（全谱达标）与 TPm（全窗判定数均值），对齐同一线性局部头，并都保留 300k 可续训 checkpoint。MLP 和教师辅助留作后续消融。

**Q4 局部头。** 首轮逐 token 使用共享线性头，从 Stage A 的同一份 $w$ 初始化。

**Q5 编码覆盖与反传。** 主对照用 384 秒以内训练谱的全部 16 秒计分窗。显存受限时测全窗前向与活跃窗反传，保持同一整谱 $x$。重叠历史作为单独对照。 [工作量估算](2026-11-29_accuracy_threshold_pooling.md#微调窗口数与计算开销)

**Q6 固定斜率。** 用逐 token 读出在 Stage A 的 val 上重测活跃比例，选 $\delta$ 后在首轮 TP 中固定。窗口级的 $\delta=0.10$ 对应 $c_0=0.35$，约 50% 的判定活跃，这个比例留作历史参照。

**Q7 报告口径确认。** rank-v1：pair / record / macro NLL + $\beta$ + lw Spearman，
配对用玩家簇 bootstrap CI，加子组与诊断；**不报 captured**（协议 §1.6）。
另外要不要同时给"legacy strict-pair"（`behavior_arm_eval.py`）的对照数字？

**Q8 编码器初始化。** 两臂都从 HPC 上的 a20d 预训练权重 `runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt` 起步，顶部 4 层解冻。

---

## 11. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-29 | 首版：三级验证、闭式解本地对拍、$\delta$ 量级标定、窗口/判定数统计、G0–G4 判据、8 个未决问题 |
| 2026-11-29 | 确定整谱求根和 300k 微调对照，补齐评测曲尾，记录 GPU 预算、学习率对照与续训状态 |
| 2026-11-29 | 评测长谱分块：>384 秒谱切成 ≤24 窗的虚拟谱，难度按块内判定数加权平均；训练不变（仍只 ≤384 秒）。HPC 仅有 24 窗缓存，块 1 起尾窗需补抽 |
| 2026-11-29 | 改用逐 token 难度头，明确判定对齐、token 特征提取和整谱聚合 |
