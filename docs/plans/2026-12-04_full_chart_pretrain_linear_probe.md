# 整谱预训练表示对比：dense full attention vs 稀疏局部+全局（linear probe）

2026-12-04 · 拟议

## 0. 一句话

在相同的 21k 整谱数据、相同的 data2vec 预训练目标、相同的 10 epoch 预算下，训练以下编码器：

- **D256**：dense full attention，d=256，L=8；
- **S256-G / S256-L**：文档方法的降宽版，d=256，L=8，G 为双向全局通信，L 为局部编码+整谱读出；
- **S512-G / S512-L**：文档原版，d=512，L=8，G/L 定义同上。

每个稀疏宽度都跑两个连接版本：

- **G（双向全局通信，主臂）**：32 个 global token 读整谱，普通谱面 token 读 local window + 全部 global；
- **L（局部编码＋整谱读出，对照）**：global token 读整谱，普通 token 只读 local window，不回读 global；global token 和读出头形状与 G 相同。

G−L 衡量“全局反馈”的增益。所有臂都**只做预训练，不做排序 fine-tune**。冻结 backbone 后，只拟合一个线性读出头：**Gaussian logloss 训练，BT rank NLL 测试**（record / pair / macro，β 在 val 拟合后冻结）。主比较是 **D256 vs S256-G**（同宽度、同层数、同参数量，只差 attention 连接）；**D256 vs S512-G** 回答“小 dense 能否追平原版稀疏模型”；**S256-G vs S512-G** 回答“原版增益是否来自宽度”；**G vs L** 回答全局反馈的增益。

## 1. 要回答的问题

1. **同宽度下的连接差异**：D256 vs S256-G，整谱全注意力是否比“局部窗口 + 全局 token”更适合学可线性解码的难度表示？
2. **原版对比**：D256 vs S512-G，参数量只有 1/4 的 dense 模型能否追平原版稀疏模型？
3. **稀疏模型内部**：S256-G vs S512-G，原版相对降宽版的增益有多少来自宽度，多少来自连接？
4. **全局反馈增益**：S256-G vs S256-L、S512-G vs S512-L，global token 把信息传回谱面位置是否有额外收益？
5. **预训练是否收敛**：10 epoch 后 masked loss 是否进入平台？表示质量是否随 epoch 继续提升？
6. **相对旧基线**：与 a20d 16 s window24 的 frozen linear probe 相比，整谱预训练是否真的改善线性可解码性？

## 2. 实验臂

| 臂 | attention | d | L | 参数量（约） | 预训练初始化 | 角色 |
|---|---|---:|---:|---:|---|---|
| **D256** | 全谱双向 full attention，21k | 256 | 8 | 6.3 M | scratch | 主臂 |
| **S256-G** | 前 4 层 local ±128；后 4 层 +32 global；global 读全谱，token 读 local+global | 256 | 8 | 6.3 M | scratch | 主臂，同宽度对照 |
| **S256-L** | 同 S256-G，但普通 token 只读 local，不回读 global | 256 | 8 | 6.3 M | scratch | 对照：无全局反馈 |
| **S512-G** | 同 S256-G 的连接 | 512 | 8 | 25.2 M | scratch | 原版主臂 |
| **S512-L** | 同 S512-G，但普通 token 只读 local | 512 | 8 | 25.2 M | scratch | 原版对照：无全局反馈 |
| D512 | 全谱 full attention | 512 | 8 | 25.2 M | scratch | 可选宽度对照 |
| random | 同 D256 / S256-G，随机初始化 | — | — | — | — | 线性头下界 |

首轮至少跑 **D256、S256-G、S256-L、S512-G、S512-L**。D512 只在主结果无法解释时补；“最后一层稠密注意力”留作后续，检验 32 个 global token 是否限制了信息传递。所有臂共用同一份数据 manifest、同一 mask 采样器、同一有效 token mask、同一评测 pair 集。

## 3. 数据与切分

- cohort：fixed180_a995。split 表里 train 有 13,035 张唯一谱；71 张缺 .osu，实际可解析 12,964 张。
- 切分：按 2026-12-04 的清洗口径，5 s 段、15 s 平滑、30% 最密段裁头尾，再按 ceil(T/420) 等分，最长 21,000 token。train 共 **95.09 M token、13,081 段**；其中 pretrain-fit 90.05 M token / 12,409 段，pretrain-val 5.03 M token / 672 段。段长 mean 7,257、median 6,234、p90 12,282、max 21,000。
- 预训练只用 train；val/test 不进入预训练。
- **预训练收敛监控**建议从 train 里固定留出 5% 谱（约 679 张）作为 pretrain-val；fit 用剩余 95%。这样 fixed180 的 val/test 完全留给线性头，避免“用 val 选预训练 checkpoint 又用 val 选线性头”的双重使用。若不想改数据量，可改用 fixed180 val 监控 masked loss，但需在报告中注明。
- 多段谱：预训练把每段当独立样本；线性头阶段把同一 beatmap_id 的各段 embedding 按判定数 p_i 汇总后加权平均，得到 chart embedding。只有 84 张 train 谱需要多段，影响 <1%。
- 所有臂使用同一份 data_manifest.json：beatmap_id、split、n_frames、token 长度、段边界、清洗参数、文件 hash。

## 4. 预训练

### 4.1 目标与模型

- 目标：沿用 a20d 的 data2vec student/teacher；span mask，mask_prob=0.065，mask_length=10；teacher EMA 0.999→0.9999；Smooth-L1 beta=1.0；top-k teacher layers 取 6。
- 前端：20 通道、100 Hz piano roll；3 层 Conv1d，kernel 5，最后一层 stride 2，输出 50 Hz token；LayerNorm。
- D256：dim=256，8 层，8 heads，FFN 1024，dropout 0.1，full bidirectional attention，padding mask。
- S256-G / S512-G：8 层，8 heads，FFN 4d，dropout 0.1；第 1–4 层 local ±128；第 5–8 层在序列末尾加 32 个可学习 global token，global 可读全谱和其他 global，普通 token 可读 local window 和全部 global。
- S256-L / S512-L：同 G，但普通 token 只读 local window，不回读 global；global token 仍读全谱和其他 global。padding mask 独立。
- 位置编码：**默认沿用文档/a20d 的连续正弦 PE**，max_frames=22000；global token 不加位置。所有臂必须用同一种 PE。这里**不需要** RoPE/ALiBi：所有臂都在 21k 上从头预训练，正弦 PE 的 0..21k 位置都见过，不存在旧 frozen probe 的“16 s 预训练位置 0..799 直接外推到 19.2k”问题。RoPE/ALiBi 只作为后续“超过 21k 的长度外推 / 随机裁切位移不变性”实验的单独消融，不进入本轮主比较。
- **为什么默认不换 PE**：旧 full-chart probe 的负结果来自 frozen a20d 只在 16 s 窗（位置 0..799）上预训练，却在 19.2k 连续位置上推理；这是训练/推理长度不匹配。所有臂都在 21k 上从头预训练后，0..21k 的正弦位置都在训练分布内，没有外推。RoPE/ALiBi 的收益主要在训练长度之外的外推、随机裁切/平移不变性、或跨任意窗口偏移共享表示；本轮是固定等分 21k 段、段内绝对位置有语义（开头/结尾/耐力段），没有这些需求。ALiBi 还会引入近因偏置，可能不适合双向整谱难度。
- 预训练时只对 chart token 计算 masked loss；global token 不设 target。

### 4.2 训练预算

- 最多 10 epoch；所有臂相同 token 预算、相同 mask 比例。提前收敛就停（见 4.3），否则跑满 10 epoch。
- token batch 建议 16k–32k token/step；按实际长度 varlen packing，不 pad 到 21k；显存不足时梯度累积。
- AdamW，LR 1e-4（a20d recipe），warmup 5%，cosine，weight decay 0.01，grad clip 1.0，bf16。
- 先做 1 epoch LR pilot：1e-4 vs 3e-4，按 pretrain-val masked loss 选一个，所有臂共用同一 LR 规则（或各自选，但报告中注明）。
- 每 epoch 保存 checkpoint；另存 best pretrain-val 和 last。日志记录 loss、target/pred variance、mask ratio、grad norm、LR、tokens/s、峰值显存。

### 4.3 收敛判据

- 每个 epoch 在固定 mask 的 pretrain-val 上算 masked loss；同时看 train loss 的移动平均。
- **收敛**：pretrain-val loss 连续 2 个 epoch 相对改善 <1%，且 target/pred variance 没有塌缩（pred/target std 比 >0.1）。最少跑 3 epoch 后再判断，避免早期噪声造成误停。
- 收敛就提前停止；否则跑满 10 epoch。本轮不自动延长到 15–20 epoch。若 10 epoch 时 val loss 仍以 >1%/epoch 下降，在报告中标为“未收敛”，线性头仍按 10 epoch checkpoint 比较，是否延长留到下一轮决定。
- 若 D256 发散/塌缩，先修 D256，不进入 S 臂比较。

### 4.4 阶段门

先跑 D256（10 epoch，或 3 epoch 后提前收敛）。检查 loss 曲线、target/pred variance 和 tokens/s；若发散或明显有 bug，先修 D256，不启动 S 臂。否则启动 S256-G/L、S512-G/L。S 臂使用与 D256 相同的规则：提前收敛就停，否则跑满 10 epoch。这样可以让 S 臂复用同一份数据 manifest、mask 采样器和 LR 结论，也不会因为等待 D256“完美收敛”而拖住整个比较。

## 5. 冻结线性读出

### 5.1 Chart embedding

主口径（所有臂一致）：

1. 冻结 backbone，前向每个 21k 段；
2. 按判定数池化：token 的判定质量 p_i（tap 1.0；LN 头/尾各 0.5；同一 token 多判定相加），z_C = Σ p_i h_i / Σ p_i；S 臂**排除** 32 个 global token；
3. 多段谱把各段的 p_i 汇总后加权平均；
4. L2 归一化，得到 z_C ∈ R^d。

次口径（只对 S 臂）：

- 32 个 global token 没有判定数，用简单均值（或固定顺序拼接）得到 native chart vector，再接同一个线性头；
- **G vs L 的主对照用这个 native global readout**，因为文档的 L 臂本来就是“global 读整谱、从 global 读出”，如果只用 chart-token 均值，L 的 global 读出会被浪费，测不到它本来要测的东西；
- D256 没有 global token，跨架构 D256 vs S-G 仍用主口径的 chart-token 判定数池化。两种读出都报，避免把“读出差异”误读成“表示差异”。

### 5.2 线性读出头：Gaussian 训练，rank NLL 测试

训练目标按 [gaussian_logloss.md](../gaussian_logloss.md) 的 Gaussian logloss 定义；**测试目标不变**，仍是 fixed180 的 BT rank NLL（record / pair / macro），β 在 val 拟合后冻结，test 只评一次。

- 输入：z_C 在 train 上 z-score；是否先 L2 再 z-score 二选一，所有臂固定。
- 标签：仓库 ℓ = log(1−ACC)，y = ℓ_B − ℓ_A；y>0 表示 B 更难。每对权重 l_p/q_p，复用 scripts/eval_scores_common.py / fit_core_readout.py 的 pair_arrays 口径。
- 分数：x_C = w^T z_C，Δx = x_B − x_A。
- 训练尺度：s_y = std(y)（train pairs）；w0 暂用一次快速 BT 拟合得到（只用于初始化和 β_train，不用于主结果）；β_train = s_y / std(Δx_0)，拟合中固定，不参与优化。
- 残差：r = (y − β_train Δx) / s_y；加权 Gaussian loss L = Σ w_n r_n² / Σ w_n + λ||w||²。
- 拟合：L-BFGS；λ ∈ {1e-4, 1e-3, 1e-2, 1e-1} 按 **val record NLL** 选（不是按 Gaussian val loss）；test 用 val 拟合的 β。
- 对照：同一 embedding 再拟合一个 BT head（加权 BCE），用来区分“Gaussian 训练目标”和“排序目标”的差异。主表以 Gaussian 为主，BT 为对照；两者共用同一 λ 网格和 val 选择规则。
- 报告 own-β、β=1、BT-β 三种 NLL，分离排序与校准；gaussian_logloss.md 已提示 Gaussian 容易靠 β 重标定。
- 不加 per-chart bias、不加 MLP、不更新 backbone。
- 报告：record / pair / macro NLL、β、覆盖、train/val/test 图数；按 player_id_base 做 2,000 次 paired bootstrap，比较 D256−S256-G、D256−S512-G、S256-G−S256-L、S512-G−S512-L，共用重采样索引。

### 5.3 基线

同一线性头协议下重跑：

- **a20d window24**：16 s 窗、judgement-weighted mean、L2、512d；这是最重要的旧基线，不能直接复用不同 pair 口径的旧数字。
- **random-init D256 / S256-G**：同架构随机权重，验证预训练是否真的带来线性可解码性。
- S / DS / E2 的 fixed180 分数作为“结构化/已训练”参照，只作背景，不与 linear probe 直接归因。

### 5.4 Epoch-wise probe

对每个臂的 epoch 1 / 3 / 5 / 最后 checkpoint（10 或提前停止）都抽一次 embedding、拟合一次线性头。这样可以看到：

- 10 epoch 是否真的比 3/5 epoch 更好；
- 某个臂是否在早期就有更好的线性可解码性；
- 最终差异是不是“还没收敛”造成的。

## 6. 判据

若各臂提前停止的 epoch 不同，除 final checkpoint 外，再报一个**共同 epoch**（例如所有臂 epoch 5）的线性头对比，避免把“训练更久”误读成“表示更好”。

主比较：Delta = NLL_D256 − NLL_S256-G（Gaussian 头；负值 = dense 更好）。

- Delta ≤ −0.002 且 95% CI 上界 < 0：dense 全注意力在同等宽度下更好。
- Delta ≥ +0.002 且 95% CI 下界 > 0：稀疏局部+全局在同等宽度下更好。
- 其余：视为等价/不确定，报告 CI，不选边。

次要比较：

- D256 vs S512-G：小 dense 是否追平原版；若 D256 明显差，说明宽度/容量是主因。
- S256-G vs S512-G：原版增益是否来自宽度。
- S256-G vs S256-L、S512-G vs S512-L：同一宽度下，global 反馈带来多少增益；主对照用 S 臂 native global readout，chart-token 均值作 sanity check。
- 长谱子集（≥300 s）单独报告，但样本少，只作方向性证据。
- 同时报告每个臂的 FLOPs / GPU 小时；若 S256 与 D256 打平但只用 1/5 计算，这是稀疏连接的实际优势。

**归因边界**：只有 D256 vs S256-G 是同宽度、同层数、同参数量、同 PE、同数据、同目标的比较，可以把差异归给 attention 连接。D256 vs S512-G 是“小 dense vs 大 sparse”的 recipe 比较，不能单独归因给 attention。首轮所有臂都 scratch；a20d 初始化只作为后续 recipe 参考，且必须先核对 a20d 预训练谱与 fixed180 val/test 的谱族隔离。

## 7. 计算预算

按 pretrain-fit 90.05 M token/epoch、10 epoch、训练 4× 前向（teacher + student）、含卷积 stem：

| 臂 | 参数量 | 前向/epoch | 10 ep 训练 | 120 TFLOPS | 60 TFLOPS |
|---|---:|---:|---:|---:|---:|
| D256 | 6.3 M | 8.065 PFLOP | 0.323 EFLOP | 0.75 h | 1.49 h |
| S256-G | 6.3 M | 1.592 PFLOP | 0.064 EFLOP | 0.15 h | 0.30 h |
| S256-L | 6.3 M | 1.567 PFLOP | 0.063 EFLOP | 0.15 h | 0.29 h |
| S512-G | 25.2 M | 5.211 PFLOP | 0.208 EFLOP | 0.48 h | 0.97 h |
| S512-L | 25.2 M | 5.154 PFLOP | 0.206 EFLOP | 0.48 h | 0.96 h |
| **合计** | — | — | **0.864 EFLOP** | **2.00 h** | **4.00 h** |

- 这是 10 epoch 上限的纯 FLOPs；提前停止会更少。实际墙钟由数据管线（21k piano roll、varlen、mask）决定，所有臂可能都变成 data-bound。先测 100 step 的 tokens/s 和峰值显存。
- 抽取 embedding + 线性头：13,081 段前向约 0.009 EFLOP，GPU 几分钟到十几分钟；线性头 CPU 几分钟。epoch-wise probe 重复 4 次，仍 <1 GPU-h。
- 所有臂各 1 seed；若主比较落在 ±0.002 内，补 seed 1/2。S256-G/L 很便宜，可直接跑 2 seeds。

## 8. 实现顺序

1. **数据 manifest**：13,081 段、token 长度、段边界、清洗参数、hash；固定 pretrain-fit / pretrain-val 划分。
2. **模型**：
   - 新增 dcr/full_chart_encoder.py：dense full-attention stack；sparse local+global stack；共用 conv stem、PE、student/teacher 包装。
   - 复用 scripts/extract_full_chart_content.py 的 FlexBlock/FlexStack 思路；S 臂加 global token 和 per-layer block mask。
   - D256 可用 FlexAttention 全 true mask，或 PyTorch SDPA flash；21k 必须避免物化 N² 矩阵。
   - **必须编译 create_block_mask**：本机 torch 2.11 的未编译实现会先物化 B×H×N×N mask；S 臂在 21k 上实测 OOM（49 GiB）。用 `torch.compile(create_block_mask, dynamic=True)` 后 smoke 通过，S 臂显存/吞吐正常。
3. **预训练入口** scripts/pretrain_full_chart.py：segment dataset、varlen collate、span mask、student/teacher、EMA、日志、checkpoint。
4. **抽取入口** scripts/extract_full_chart_embed.py：冻结前向、判定数加权池化、global-token 另存、多段聚合、npz。
5. **线性头** scripts/fit_linear_probe_full_chart.py：复用 fit_pretrained_probe.py 的 L-BFGS，但改成 record-weighted pairs、lambda 在 val 选、beta 在 val 拟合、调用 eval_scores_common 输出指标。
6. **正确性测试**：
   - 短序列上令 local window 覆盖全谱、G=0，S 臂应逐位等于 dense；
   - 改变远处 token，确认 global token 能传递信息、local-only 不能；
   - padding / 多段 / mask 位置 / teacher 不 mask / 梯度检查；
   - D256 与 S256 参数量、初始化 seed、数据顺序核对。
7. **运行顺序**：D256 100-step smoke → S256-G/L smoke → S512-G/L smoke → 五个 pretrain run（最多 10 epoch，提前收敛就停；可并行）→ epoch-wise embedding → 线性头 → 报告。
8. **产物**：config、checkpoint、loss 曲线、manifest、embedding、probe scores、metrics.json、bootstrap JSON、docs/full_chart_pretrain_linear_probe_results.md。

## 9. 风险与解释

- **10 epoch 从 scratch 可能欠拟合**：尤其 S512 25 M 参数只有 994 M token 训练。用 epoch-wise probe 判断；若 10 epoch 仍在明显改善，在报告中标为“未收敛”，本轮仍按 10 epoch 比较，下一轮再决定是否延长。
- **S256-G/L 比 D256 便宜约 5×**：同 epoch 比较是“表示质量”，不是“等算力”。若 S256-G 打平，稀疏连接在效率上胜；若 D256 略好但贵 5×，要按目标选择。
- **判定数加权均值可能稀释局部难度**：整谱难度不是 token 加权均值；主口径为了所有臂一致用 p_i 加权均值，另用 S 臂 global token 和 D256 加权 mean+max 作敏感性检查。若这个读出下所有臂都很差，不能直接判死全注意力，先检查读出。
- **PE 不匹配**：旧 full-chart frozen probe 的负结果来自 16 s 预训练位置 0..799 直接外推到 19.2k，而不是正弦 PE 本身；本计划所有臂都在 21k 上从头预训练，位置 0..21k 都见过，默认正弦 PE 足够。RoPE/ALiBi 只用于后续长度外推/位移不变性消融，不作为本轮前置条件。
- **a20d 初始化泄漏（仅后续可选）**：首轮全部 scratch，不涉及；若后续补 S512-a20d，必须先查 a20d 预训练谱与 fixed180 val/test 是否重叠，有重叠则只报 train/val 诊断。
- **数据管线是瓶颈**：21k piano roll 构建可能比 GPU 前向慢；先 profile，必要时预构建段缓存（13,081 段 × 20ch × ~14.5k 帧 float16 约 8 GB，可放内存/SSD）。

## 10. 待确认

1. **Gaussian 目标的作用域**：我理解为预训练仍是 data2vec masked loss，只有**线性读出头**用 Gaussian logloss；测试仍是 fixed180 的 BT rank NLL（record/pair/macro），不是 token-level 的 E2 d_i 回归。这个理解对吗？
2. **β_train 的初始化**：gaussian_logloss.md 用 noteweight 初始化 w0；线性头这里暂定先用一次快速 BT 拟合得到 w0，再算 β_train = s_y / std(Δx_0)。是否同意，还是希望用 noteweight 初始化或固定尺度？
3. **pretrain-val**：用 train 内 5% holdout 监控 masked loss，还是直接用 fixed180 val？前者更干净，后者不改数据量但 val 会被预训练 checkpoint 选择和线性头各用一次。
4. **判定数池化的细节**：p_i 按 token 级判定质量（tap 1.0、LN 头/尾各 0.5、同 token 多判定相加），S 臂排除 32 个 global token，主读出只用 p_i 加权的 chart token 均值；G vs L 另用 S 臂 native global readout 作主对照。确认这个口径？
5. **数据口径**：所有臂都用 21k 等分后的 95.09 M token（pretrain-fit 90.05 M），还是 S512 保留文档的 ≤500 s / 25k 整谱口径？为了可比，我倾向所有臂都用同一份 21k 段。
6. **提前停止的 patience**：暂定最少 3 epoch、连续 2 个 epoch 相对改善 <1% 就停；否则 10 epoch。这个 patience 是否同意？
