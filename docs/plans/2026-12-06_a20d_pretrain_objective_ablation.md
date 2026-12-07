# a20d 预训练目标三臂对照：实现计划

> 状态：待实现、待运行。只比较现有 20 通道短窗编码器；不改整谱模型，不重跑 CM3P，不改正式排行或发布产物。

## 1. 研究问题与三臂

**在相同的输入、编码器和下游排序任务下，预训练相比从零监督有没有增益？其中预测 EMA 教师表征，是否比直接重建被遮盖的谱面输入更好？**

| 臂 | 下游编码器初始化 | 预训练时遮盖位置的目标 |
|---|---|---|
| `RAND` | 同一随机起点，直接做行为监督 | 无 |
| `RECON` | 从该随机起点预训练 | 被遮盖的 20 通道帧数值，不用教师 |
| `D2V` | 从该随机起点预训练 | 完整谱面窗口上的 EMA 教师上下文表征 |

主比较是 **D2V−RECON**；**D2V−RAND** 和 **RECON−RAND** 分别衡量两种预训练相对从零监督的价值。差值以 NLL 计，负值更好。假设是：直接补帧容易靠节拍插值和预测稀疏通道的背景值取得低损失，教师目标则可能学到更适合难度排序的上下文表征。可检验的预测是 D2V 的冻结读出比 RECON 强，优势在同预算全量微调后仍保留。若只在冻结读出上赢，只能说表征更易读出；若只在早期微调预算赢，则只能说在这条训练轨迹上更早达到同等排序表现。

旧结果不是本实验的对照权重：H4 clean 的 top-4 微调比随机全训低 0.003185，未到旧实验的 0.005 门槛；H4c s1 的 `T_conv` 与 D 臂在 1M 的 pair NLL 是 0.56849 / 0.56852，但 D 冻了底层且用了辅助监督。已跑过的 masked-core 重建只训练了 a20d 之上的上层 Transformer，也不能回答这里的问题。[旧 clean 结果](../e1_fix_clean_results.md) · [H4c 结果](../results_unified.md) · [上层重建](../fixed180_stamina_s_ds_results.md)

## 2. 数据与隔离

- **主协议用 H4c s1。** 最终行为训练、β 校准和测试沿用 `data/processed/step1_h4c_s1.parquet` 的 train/val/test。测试是新账号、新谱；val 账号可以和 train 重叠，这是该协议的设计。行为标签是同一玩家段内不同谱的 ACC 顺序。不要混用 fixed180/a995 的标签与 NLL，也不要把模型 seed 当作新数据划分。
- **预训练池单独做干净划分。** 从 `data2vec_main/splits/h4c/pretrain_ids.txt` 出发，按 `data/processed/beatmap_meta_full.csv` 排除与 val 或 test 共享 `beatmapset_id` 的谱，再排除和 val/test 原始谱面文件内容哈希重复的谱。当前本地核对：旧清单有 **12,767** 张，其中 **1,179** 张直接出现在 H4c s1 val；移除 val/test 谱族后有 **8,842** 个候选 ID，尚未做解析和内容哈希 QA。不能直接将旧 a20d checkpoint 用在主三臂。这里控制的是谱族和文件内容重合，不代表已排除所有跨谱族的相同音频。
- **行为训练不随 SSL 缩池。** 仍用原 H4c train 行；允许 SSL 池与 train 交叠。预训练抽窗、输入目标统计、SSL 诊断只使用 SSL 池，不读行为标签。两种 SSL 必须用同一最终清单。在预检锁定可评分谱，记录缺缓存、解析失败、非 4K 或短谱的处理；每臂评测分数必须覆盖同一份清单，不可看结果后取交集。
- **只看 val 做 pilot 决策。** 按 `player_id_base` 的稳定哈希把 H4c val 分成约各半的 `val_cal` / `val_gate`，同一账号的所有段不得拆开；记录两侧有效比较数。Pilot 用前者拟合 β，后者看排序表现。确认预算和判据全部锁定后才测 test，正式 β 用全量原始 val 拟合。
- **预检产物。** 记录唯一样本数、各 split 的谱/谱族/账号/玩家段/有效比较数、metadata 缺失和冲突、SSL 与 val/test 的谱族/文件哈希交集、可评分谱数量。保存 split、配置、有效 ID 清单及代码版本/未提交 diff 的指纹；metadata 不可判定或评测覆盖漂移时不启动训练。

## 3. 预训练实现

### 共用骨干、采样和遮盖

复用 [a20d 配置](../../data2vec_main/configs/audio_style_a20.yaml)：100 Hz × 20 通道，长度 16 秒，三层卷积，输出 800 个 50 Hz token；12 层、512d、8 头的双向 Transformer。一个 seed 先保存同一份随机 `conv.*`、`student.*` 和 `mask_emb`。RAND 直接用随机 backbone，另两臂预训练后只移交 `conv.*` / `student.*`，不移交 mask embedding、预测头、教师或预训练优化器。

- 沿用 50 Hz span mask 的 `mask_prob=0.065`、`mask_length=10`（0.065 是采样参数，不是最终遮盖比例）。两臂学生都先将 token `j` 对应的有效 100 Hz 帧 `2j,2j+1` 在全部通道置零，**再进卷积**；卷积后再在同一组 token 上换成 mask embedding，然后加位置编码。不能只 mask 卷积输出：邻近未 mask token 的卷积感受野能含有被重建的原始帧。也不能只给 RECON 增加卷积前遮盖；否则两个学生接收到的信息不同。
- 例：token 100–109 被遮盖时，学生看不到原始帧 200–219 的任何通道。RECON 要补回这 20 帧的数值，D2V 要匹配对应的 10 个教师 token；D2V 教师读未遮盖的原输入。若末尾只有一个真实输入帧，RECON 只算这半个 token 的有效目标，D2V 用现有有效 token 定义。padding 从不进入损失分母。
- 每 seed 保存按 epoch 排序的 `(step, chart_id, crop_start, valid_len)` 清单：每谱每 epoch 随机抽一窗，batch 16，丢弃尾部不满批。mask 由独立的 `(seed, step)` 随机流确定；若整批没有目标，共同重采 mask，不分别跳步。记录实际窗口、有效/遮盖 token、计划哈希，不落盘 20 通道张量。配对臂的序列或计数不同就视为 QA 失败。

### RECON：重建原输入

将未遮盖原 `x` 的相邻两帧直接堆成目标 `[batch,800,2,20]`，不做两帧平均。学生每个 512d 输出接 `Linear(512,40)`，reshape 后只在 mask 内的有效输入帧取损失。目标使用 SSL 池的固定有效窗样本估计逐通道 `mean/std`，做 `(x−mean)/max(std,0.1)`；统计存档，不改编码器输入标度。用 FP32 Smooth-L1（β=1），对有效目标帧和通道等权平均。记录只预测训练均值的误差、base/release/tempo/SV/kiai 分组误差，以及非零 tap/release/SV-change 帧的误差，避免把「只输出背景就能降低平均 loss」错当成有用重建。无 EMA、无教师前向、不加额外监督。

### D2V：预测上下文化目标

复用 [现有模型](../../data2vec_main/d2v_main/model.py) 的共享卷积、教师 eval/no-grad、教师 Transformer 的 FP32 EMA、顶 6 层逐层 LayerNorm 后平均及线性 `512→512` 头。两臂都用 FP32 Smooth-L1（β=1），D2V 只在同一批被遮盖的有效 token 上回归；记录 teacher/student 方差、检查坍塌，不把 D2V 和 RECON 的 loss 数值横比。

### 共用训练日程与归因

SSL 共用 20 epoch、AdamW `lr=1e-4`、weight decay 0.01、5% warmup、余弦衰减、grad clip 1、学生 bf16。用固定 epoch 20 导出作为主比较，ep5/10 留作诊断；不按各自 SSL loss 挑最优。两预测头都是单层线性头，但输出维度和教师开销天生不同：匹配的是 backbone、学生可见上下文、数据曝光和更新数，不是总 FLOPs。实验检验**完整教师目标配方**，不能单独归因给 EMA。这里的双重遮盖也不同于历史 a20d 的卷积后遮盖；若要把结果归到旧配方，确认阶段之后另补 `D2V_LEGACY_MASK`，只去掉学生卷积前的遮盖，与新 D2V 同预算配对，不混入主三臂。

## 4. 下游训练和评测

1. **所有臂都全量微调。** `step2_chart_encoder.py --task rank --loss bt --pool mean --freeze none --rank-weighting pair`。沿用有效 token 均值、按窗口判定量聚合（零判定走既有 fallback）、512→256→1 ChartHead。没有外部特征、辅助头或 top-k 冻结。每 seed 三臂使用同一个 ChartHead 起点、独立且配对的下游 dropout 和采样随机流。
2. 训练每步 4 个玩家段、每段最多 6 谱；每谱随机 4 窗。评测同一非重叠窗序列，最多前 24 窗。沿用 `T_conv` AdamW：encoder/head 固定 LR `5e-5/5e-4`，weight decay `0.01/0.05`，grad clip 1，bf16。关闭早停和周期性评测；按同一轨迹保存 100k、300k、1M pair views，核对真实 pair views、row views、steps、训练流哈希；最后一个 batch 越过阈值是正常的，跨臂不一致不是。
3. **机制诊断。** Pilot 另用三个初始化（含随机）抽取相同窗的冻结特征，在共同 train 对上拟合同一 L2 线性 BT 头，比较 `val_gate`。固定特征汇聚和正则，不为各臂单独调参。不把该探针代替 full-FT 主结果。100k/300k 更多用于检查曲线：较早达到同一 NLL 只表示较省有标签更新，不等于减少独立标注数据或总算力。
4. **主指标为 1M test record NLL。** 沿用 [rank-v1](../rank_protocol.md) 的全有效 pair 口径，按玩家段记录数加权、平局标签 0.5，不使用 ceiling 覆盖的 strict 子集。每 checkpoint、每臂、每评测口径分别在 val 拟合 β 并冻结；同时报 pair/macro NLL、Spearman、覆盖率、β 及 β=1 诊断。校准用完整可用 val 比较，不因某一臂表现变化调整对数。
5. **与玩家样本和训练 seed 两种不确定性分开。** 以 `player_id_base` 为簇做 ≥2,000 次配对 bootstrap，保留每段自身 record 权重；所有臂和 seed 共用重采样索引，β 不在 bootstrap 内重拟合。先在每 seed 算差，再报告三对模型的均值、各 seed 差值/范围及固定这三对模型时的玩家抽样 CI，不先平均谱分做 ensemble。玩家 CI 不代表跨训练 seed 或跨 split 的泛化；需要时将谱族聚类作为敏感性分析。

## 5. 阶段、放行与算力

| 阶段 | SSL | 行为训练 | 评测 |
|---|---|---|---|
| Smoke | 每个 SSL 臂同 seed 20–50 步，测试中断恢复 | 三臂各约 2k views | 仅 val；先验收张量、梯度、哈希和覆盖 |
| 单 seed pilot | seed 0，两 SSL 臂各 20 epoch | 三臂各到 300k，存 100k 和 300k | 仅 val；看差值、曲线和冻结诊断 |
| 正式确认 | 固定配方补 seed 1、2 | 三臂各到 1M，保留早期快照 | 锁定配置与判据后统一测 test |

- **Pilot 资源门槛：0.002 record NLL。** 任一 SSL 臂在 300k 领先 RAND ≥0.002，或两个 SSL 臂相差 ≥0.002 且至少一个领先 RAND ≥0.001，就推进全部三臂。若两臂相对 RAND 的 CI 下界都大于 −0.002，且 100k→300k 无持续有利趋势，停止扩跑；只说本 pilot 不支持这个量级的收益。其余不确定情况仅把 seed 0 三臂一起延到 1M、仍只看 val，应用同一门槛一次；仍不清楚就报告不确定，不查看 test、不追加架构搜索。数据、掩码、坍塌或训练异常先修，不算作负结果。0.002 是事先定的实际意义阈值，不是已测的最小可检测效应。
- **正式判读。** D2V−RECON 平均 ≤−0.002、主 CI 上界 <0、三 seed 同向，才说教师目标优于该传统重建配方；还要 D2V−RAND 也过同一标准，才说它相对不预训练有实际收益。若两个 SSL 均过 RAND 标准，且 D2V−RECON 区间完全在 ±0.002 内，只支持「预训练有用」，未见目标之间有实际意义的区别。区间宽则不能说等效。若 RECON 明确胜出也照实报告；1M 时 RAND 若尚在明显追赶，不宣称任何臂达到最终性能上限。
- **预算量级。** 8,842 个候选全可用时为 `floor(8842/16)=552` 步/epoch；20 epoch 约 11,040 步、17.7 万窗口或 1.41 亿 padded 学生 token/SSL 臂。历史 A800 a20d 实测 15,940 步约 28m25s，历史 `T_conv` 1M 实测约 3.0 小时含末次导出。保守粗估：两 SSL 臂合计 0.5–1.2 GPU 小时/seed；完整 300k pilot 约 3.5–5 GPU 小时；正式三 seed 三臂各 1M 约 29–34 GPU 小时，另留评分和排队时间，能精确续跑的 pilot 不重复计费。用 smoke 刷新吞吐/显存估计。报告教师前向开销、峰值显存、SSL/FT 实耗；不把等窗口数当等算力结论。

## 6. 实现与验收

| 改动 | 契约 |
|---|---|
| 新增 `scripts/prepare_a20d_objective_ablation.py` | 写 clean IDs、窗口计划和计划哈希、训练池统计、pilot split、`data_qa.json`；不覆盖已有 split 或实验目录 |
| 扩展 `data2vec_main/d2v_main/train.py` 及必要的 `data.py` / `model.py` | 显式启用新遮盖、`recon/data2vec` 和按清单采样；旧 CLI 保持原配方。RECON 不创建 EMA 或执行教师前向。新格式保存严格 backbone 导出和可恢复状态（optimizer、RNG、step、采样 cursor、配置/统计哈希） |
| 扩展 `scripts/step2_chart_encoder.py` | 增加 `--init-backbone` 严格加载 conv/student，不扩通道、不宽松补齐 backbone；加独立 `--head-seed`、`--skip-final-export`。确保 `--score-splits val` 真正只编码并评测 val；当前训练结束会自动打 test 分。精确续训恢复 optimizer、RNG 和采样位置，不能拿 weights-only 快照冒充续训 |
| 新增 `scripts/eval_a20d_objective_ablation.py` 与 `scripts/slurm/h4c_a20d_objective_ablation.slurm` | 训练、val 和最终 test 分开。检查覆盖与哈希；合并分数后调用 `rank_metric_suite.py` 验证点估计，配对版实现同一 all-pair record 口径（不要复用旧 strict-pair 完成脚本） |

现有入口参考：[SSL 作业](../../scripts/slurm/h4c_pretrain.slurm) · [T_conv 超参](../../scripts/slurm/h4c_std_patch.slurm) · [BT 脚本](../../scripts/step2_chart_encoder.py) · [统一指标](../../scripts/rank_metric_suite.py)。训练产物放 `runs/a20d_objective_ablation/h4c_s1/<stage>/<arm>/seed<seed>/`；新输出不能写到旧 run 下。保留清单、配置和环境版本、backbone 与 checkpoint 哈希、SSL 指标、FT 流摘要、逐谱分数、β、配对 CI 及运行计时。

### 启动接口（实现后可执行）

在仓库根目录、已装 Torch/NumPy/pandas/PyArrow 的 DCR 环境运行。数组下标为 `3*seed+arm_index`，臂顺序 `RAND,RECON,D2V`。每段作业完成并查看产物再提交下一段；确认阶段默认不读 test 指标，最终打分单独用有 GPU 的节点执行。

```bash
export PYTHONPATH="$PWD:$PWD/data2vec_main"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OUT=runs/a20d_objective_ablation/h4c_s1
python scripts/prepare_a20d_objective_ablation.py \
  --split-table data/processed/step1_h4c_s1.parquet \
  --candidate-ids data2vec_main/splits/h4c/pretrain_ids.txt \
  --meta data/processed/beatmap_meta_full.csv --osu-dir data/osu_cache \
  --config data2vec_main/configs/audio_style_a20.yaml --seeds 0,1,2 --out "$OUT"
sbatch --array=0-2 --export=ALL,STAGE=smoke scripts/slurm/h4c_a20d_objective_ablation.slurm
sbatch --array=0-2 --export=ALL,STAGE=pilot scripts/slurm/h4c_a20d_objective_ablation.slurm
python scripts/eval_a20d_objective_ablation.py --root "$OUT" --stage pilot
# Pilot 放行并锁定分析方案后：
sbatch --array=0-8 --export=ALL,STAGE=confirm scripts/slurm/h4c_a20d_objective_ablation.slurm
# 确认矩阵完成后，在 GPU 节点上：
python scripts/eval_a20d_objective_ablation.py --root "$OUT" --stage test --device cuda
```

### 必过检查

- 合成奇数有效帧、短窗 padding 及双通道/多通道边界样例；改变 mask 内的原帧，学生实际输入不变，RECON 目标和 D2V 教师输入变化；不能原地改写用于构造目标的原窗口。
- RECON 没有教师调用；两 SSL 臂初始 backbone、窗口/mask/有效 token 哈希相同。RAND backbone 与 SSL step 0 一致。下游可训练参数名/数量、初始 ChartHead 与训练流跨臂一致；`bad_batches=0`。
- 中断恢复与连续运行的窗口/掩码、下游 pairs/crops、step 及 optimizer 状态一致；同设备重复评分最大绝对差 ≤ `1e-6`。续跑不满足该条件则从共同起点重跑，不宣称无缝续训。
- Pilot 的评测器拒绝 test；正式阶段校验配置锁和完整矩阵。所有 score 表覆盖锁定清单，β 拟合不引用 test。主点估计和 `rank_metric_suite.py` 的差 < `1e-8` 后才能报告配对 CI。
