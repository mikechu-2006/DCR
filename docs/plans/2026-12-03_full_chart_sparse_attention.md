# DCR 50 Hz 整谱稀疏注意力实验设计与实现计划

2026-12-03 · 拟议实验

## 目标与现有证据

将 500 秒以内的 4K 谱面按 a20d 的 50 Hz 分辨率作为连续序列输入，最长约 25,000 个 token。用局部滑窗保留按键细节，用 32 个可学习的全局 token 在远距离谱段之间传递信息，再通过玩家内的 Bradley–Terry 排序损失训练整谱难度分数。首轮检验全局通信是否改善排序，以及单一难度头能否追平显式阈值与历史修正。耐力相关语义另有验证目标。

- 旧 50 Hz 探针冻结 a20d、将输入截到 384 秒并均值池化。滑窗的 test pair NLL 为 0.583545，同实验的独立 16 秒窗对照为 0.580081。这组结果衡量的是冻结编码和均值读出。 [全曲冻结探针](../full_chart_probe.md)
- `fixed180_a995` 上，旧的因果 CLS 位于序列开头，读不到谱面。修复后 `tail_g` 的 test record NLL 为 0.637783，而双向 CLS 加判定加权 core 均值及谱级统计的 `cls_hbar` 达到 0.562379。S、DS 和 E2 在原报告上分别是 0.556961、0.558842 和 0.559046。首轮以共同的 ≤500 秒谱集和新校准重评这些参照。 [修复后的冻结读出](../fixed180_stamina_s_ds_results.md)
- S 的 `s` 按谱内位置打乱后，test pair NLL 从 0.555850 升到 0.596420。原 `s` 与同位置的局部难度相关约 −0.46，控制长度和难度后，stamina 标签谱的 `s` 也未升高。这支持上下文校准对排序有用，耐力语义需要独立验证。 [S 的位置消融](../fixed180_stamina_s_ds_results.md) · [耐力标签检验](../fixed180_stamina_tag_semantics.md)

## 模型与对照

沿用 a20d 的 20 通道、100 Hz piano roll 和步幅为 2 的卷积 stem。输入覆盖从谱面时间零点到最终判定边缘，保留真实静默间隔和长按状态。卷积后每个 token 对应 20 ms。沿用 a20d 正弦位置编码，按整谱连续坐标生成至少 25,000 个谱面位置，绝对时间和原有短序列的编码保持一致。batch padding 有独立 mask。 [a20d 配置](../../data2vec_main/configs/audio_style_a20.yaml) · [a20d 编码器](../../data2vec_main/d2v_main/model.py)

首轮取 a20d student 的前 8 层连续权重，宽度 512、8 头、FFN 2048，保留 pre-norm 和 GELU。前 4 层每个位置看前后各 128 个 token，单层最多访问 257 个谱面位置，对应左右各 2.56 秒。第 5 层加入 32 个共享的可学习初始向量，各自为 512 维。后 4 层更新这些向量和原谱面 token。每个全局向量都能读取整谱和其他全局向量。在主实验中，普通 token 也能读取全部全局向量。第 5 层汇入全局向量的远处信息，第 6 层就能被另一谱段读取。取第 8 层的 32 个向量，按固定顺序拼接后经小 MLP 输出一个难度标量。

| 实验臂 | 第 5–8 层的连接 | 要回答的问题 |
|---|---|---|
| 局部编码＋整谱读出 | 全局向量读整谱，普通 token 只读滑窗。全局向量和读出头与主臂形状相同。 | 局部编码加一个可学习整谱读出，能达到什么水准？ |
| 双向全局通信 | 全局向量读整谱，普通 token 读滑窗及全局向量。 | 让整谱信息反馈给谱面位置，有没有额外排序增益？ |
| 最后一层稠密注意力 | 沿用双向全局通信，在第 8 层开放所有有效 token 的两两连接。 | 原始 token 直接交换信息，能否补足经 32 个全局向量传递的局限？ |
| 已有参照 | 重评 S、DS、E2 和 `cls_hbar` 的分数，必要时补齐共同谱集。 | 端到端整谱头能否追平已验证的结构化方案？ |

首轮先跑表中的前两臂，共用初始化、输入、输出头、比较采样和训练预算。如果排序上的差距值得追踪，用最后一层稠密注意力做补充对照，先测 ≤128 秒完整谱和 25k token 的 GPU 资源，再决定覆盖范围。完整稠密对照与同长度谱集上的稀疏模型比较。

结构依据来自 Longformer 的双向局部与全局连接，以及 ETC 的独立全局输入。BigBird 提供另一种远程连边设计，在滑窗与全局连接上加随机连接。DCR 首轮固定 ±128 和 32，以便单独检验全局信息反馈。 [Longformer](https://arxiv.org/abs/2004.05150) · [Hugging Face 实现](https://huggingface.co/docs/transformers/en/model_doc/longformer) · [ETC](https://aclanthology.org/2020.emnlp-main.19/) · [Google ETC 实现](https://github.com/google-research/google-research/tree/master/etcmodel) · [BigBird](https://arxiv.org/abs/2007.14062)

## 数据、损失与评测

1. **谱集。** 使用 `fixed180_a995` 原有 train、val、test 划分。合并去重后的 `h4c_a20d_window_notes.parquet` 帧数，缺失项按 DCR 的 .osu 解析器补查，确认帧数后再冻结共同清单。以 `n_frames ≤ 50,000` 作为 500 秒口径，只整首纳入符合条件的谱。当前已确认 train / val / test 有 12,907 / 1,439 / 1,342 张，分别有 71 / 9 / 0 张的时长仍待解析或核实。还须核对初始化 checkpoint 对 val/test 的谱族隔离，以及各参照的分数覆盖。 [划分说明](2026-12-03_stamina_linear_transformer_plan.md) · [帧数表](../../data/processed/h4c_a20d_window_notes.parquet) · [谱面解析器](../../data2vec_main/d2v_main/charts.py)
2. **损失。** 在共同谱集过滤记录后，复用 `pair_arrays` 构造约 200 万玩家窗口内的比较。每个窗口有 $l_p$ 条有效记录，抽 $q_p$ 对，每对权重为 $l_p/q_p$。分数越高表示谱越难，$y=1$ 表示玩家在 A 表现更好，平局为 0.5。训练的比较 logit 为 $x_B-x_A$，用 FP32 计算加权 BCE。两条神经臂共用比较表和每步抽样索引。 [比较构造](../../scripts/fit_core_readout.py)
3. **评测。** 主指标是 record NLL，报告 pair、macro NLL 和覆盖。以 val record NLL 选 checkpoint，按评测口径在 val 拟合每臂的 $\beta$ 后冻结。预先报告至少一张谱在 300–500 秒的比较子组，沿用对应臂的全体 val $\beta$，同时报谱数、比较数和玩家数。用 `player_id_base` 做 2,000 次配对 bootstrap，共用重采样索引。主验收一次性用 test。 [排序评测协议](../rank_protocol.md) · [配对 bootstrap](../../scripts/paired_bootstrap_scores.py)
4. **判定。** 对照差值为新模型减参照。全局反馈有增益要求其相对局部臂的 record NLL 差值 95% 区间上界小于 0。首轮把 **+0.002 record NLL** 作为拟议的不劣界，比较对象由 val 在结构化参照中选定。区间跨过判定线时，保留估计值和区间，后续由第二个 seed 或按谱族留出的划分确认。若 1,000 步时 val 仍在改善，可按共同预算继续训练。 [DCR 原整谱实验的容许差](2026-12-01_whole_chart_core_pooling.md)

## FLOP 预算

一次乘加记 2 FLOP。宽度 $d=512$，每层有 $n$ 个参与计算的 token，单头允许 $P$ 个有向注意力位置对，主要前向成本近似为 $24nd^2+4dP$。滑窗半径 $r=128$，当谱面长度 $N>r$ 时，普通 token 对数为 $(2r+1)N-r(r+1)$。双向全局层另加 $2NG+G^2$ 对，$G=32$，其投影和 FFN 使用 $n=N+G$。卷积 stem 约为 $2{,}723{,}840N$ FLOP。训练以可训练部分约 3 倍前向估计，冻结部分只计前向。实测还包含 padding、块计算、softmax、激活重算、优化器及数据开销。 [卷积与 Transformer](../../data2vec_main/d2v_main/model.py) · [FlexAttention](https://pytorch.org/blog/flexattention/)

| 单谱长度 | 前向 | 冻结 stem 与前 4 层，前向和反传 | 全解冻，前向和反传 |
|---|---:|---:|---:|
| 160 秒，8,000 token | 0.46 TFLOP | 0.91 TFLOP | 1.39 TFLOP |
| 320 秒，16,000 token | 0.93 TFLOP | 1.82 TFLOP | 2.78 TFLOP |
| 500 秒，25,000 token | 1.45 TFLOP | 2.84 TFLOP | 4.34 TFLOP |

- 已确认的 12,907 张训练谱共有约 9,621 万 token。每谱各做一次全解冻前向及反传约 **16.70 PFLOP**。最后一层稠密的对应成本约 **22.05 PFLOP**，500 秒单谱约 **8.14 TFLOP**。
- 用固定 seed、每步抽 128 对并去重的现有流程模拟了 1,000 步。平均每步为 233 张谱、223 万 token。首次无梯度打分和重跑反传都计入时，主臂每步约 **383 TFLOP（冻结）**或 **517 TFLOP（全解冻）**。200 步冻结加 800 步全解冻约 **0.49 EFLOP／臂**，两条首轮神经臂合计约 **1 EFLOP**。这是基于真实长度和抽样的理论估计。 [每步采样与回放](../../scripts/fit_core_readout.py)
- 以每卡有效吞吐 50–100 TFLOP/s 做情景换算，两臂约 **2.7–5.4 GPU 小时**，另计验证、编译与启动。25k-token 的训练显存和有效吞吐由 smoke 实测决定。训练日志同时记真实 token、padding 后 token、比较次数、唯一谱和实际 GPU 时间。

## 实现顺序

### 1. 校验数据与初始化

- 生成包含谱 ID、split、帧数、有效 token 数和排除原因的共同清单。抽查 tap、LN 首尾、长静默、非偶数帧和接近 500 秒的谱。确认所有评分臂共享同一谱集合和比较索引。
- 继续使用原 H4c a20d 预训练 student。旧全曲探针记录的 checkpoint 路径是 `runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt`，当前工作区该路径缺文件。运行前从原训练产物核验来源、训练谱族和权重哈希，再核对前 8 层、stem 与 norm 的加载情况。 [预训练权重记录](../full_chart_probe.md)

### 2. 接入连续整谱训练

- 将现有 `FlexBlock`、`FlexStack` 及整谱 piano roll 构造移到可被训练入口复用的位置。拟新增 `dcr/full_chart_encoder.py` 和 `scripts/fit_full_chart_rank.py`。模型接收整谱 roll 和有效长度，训练脚本负责比较采样、回放、校准及导出。保留原冻结探针入口用于回归核对。 [可复用的整谱前向](../../scripts/extract_full_chart_content.py)
- 在 PyTorch FlexAttention 中按层应用两种 mask。按长度分桶，复用静态块布局并根据真实长度屏蔽 padding。可按块坐标生成稀疏布局，优先避免逐谱构造 25k × 25k 的逐点 mask。最长谱允许单谱 micro-batch。
- 一个优化步先收集并去重比较涉及的谱。显存足够时可以直接反传。采用回放时，先无梯度打分，按当步加权 BT loss 汇总每谱 $\partial L/\partial x_C$，再用同样的 micro-batch、mask 和精度重跑，反传 $\sum_C x_C\,\partial L/\partial x_C$，然后更新一次。首轮 dropout 取 0，以便回放与直接反传对齐。 [现有回放流程](../../scripts/fit_core_readout.py)
- 首轮 BF16 模型前向、FP32 loss，使用 AdamW 和梯度裁剪。前 200 步冻结 stem 和前 4 层，后 800 步全解冻，已预训练层用比新向量及读出头更低的学习率。两臂共用同一训练日程。断点记录模型、优化器、步数、采样种子和数据哈希。

### 3. 验收、运行和导出

1. 在短序列上用稠密布尔 mask 对照稀疏前向和梯度。改变一个远处 token，检查它可以影响全局向量，也可以在两层后影响主臂的目标位置。局部编码臂的远处变化可以影响整谱读出，仍受普通 token 的局部感受野约束。另核对 padding 和单谱／分桶结果。
2. 用小批比较检查 BT 符号、tie 和 record 权重，直接反传与回放对齐。在固定小训练子集检查两臂能稳定降低训练 NLL。用 8k、16k、25k 序列实测前向、反传、编译、峰值显存和持续步时，据此敲定 micro-batch。
3. 固化共同谱集和实验配置，跑两条 1,000 步 pilot。以 val 检查训练曲线及两臂差值，按共同预算决定是否续跑。正式汇报前冻结比较集合、模型、$\beta$ 和子组定义。
4. 在独立运行目录保存 `data_manifest.json`、共同谱清单、pair 哈希、checkpoint、训练与资源曲线、按 `beatmap_id` 对齐的谱分、`metrics.json` 和配对差汇总。同步记录 checkpoint 来源、模型参数和实际 FLOP 估计。

## 整谱耐力读出的验证

**表示探针。** 冻结正式排序模型，在最后 32 个全局向量上拟合线性头，分别预测玩家 stamina 标签及 MinaCalc 的 `msd_stamina`。按 beatmapset 留出，和只用时长、判定数、BPM、LN 占比及局部难度分位数的基线比较。标签分析报告标注覆盖，优先在有投票的谱集上做难度和时长匹配。MinaCalc 分数提供算法定义的参照。jack、stream 等谱面属性也可用同一协议检查。 [玩家标签](../../data/processed/chart_user_tags_1k.parquet) · [MinaCalc 的 MSD 字段](../rank_eval.md)

**排列反事实。** 在静默边界附近构造匹配谱对，尽量保持难段内容、总时长、判定数及休息总量一致，改变休息是在难段之间穿插还是集中在别处。记录局部难度分布与边界变化，报告整谱分数变化以及两条神经臂的差异。这项测量检验模型对连续负荷与休息安排的敏感性。反事实谱仅提供模型输入，玩家表现的结论来自独立行为数据。

**行为验证。** 若能取得 replay 或分段判定，用相同玩家、相同目标段和相同紧邻上下文的比较，改变目标段之前更早的负荷或可恢复时间。读出监督是目标段实际判定损失。按目标段末尾截取输入，从卷积前屏蔽其后的谱面；对逐判定的预测只提供目标内容和允许使用的历史。控制玩家技能、谱面版本与播放速率，检验高负荷历史后的额外失误和休息后的恢复，再以同一玩家簇估置信区间。整谱 stamina 分数可定义为指定玩家群体在匹配历史对照下，每个目标段的预测额外失误按判定数加权的平均值。当前整谱 BT 数据足以做排序、表示探针和排列敏感性实验，行为读出以分段判定数据为前提。 [DCR 对历史修正可识别性的讨论](2026-12-02_local_difficulty_anchor_plan.md)
