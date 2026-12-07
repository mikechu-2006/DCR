# D2V 属性输入 × E1 排序微调 × E3 教师均值实现计划

状态为待实现、待实验。本文是交给执行 agent 的首轮方案。目标是只凭一张新谱面的 `.osu` 输出全局难度 `d`，并检验属性编码器经过充分的 E1 微调后，E3 教师是否还能改善同玩家的 best ACC 排序。

**首要结果是固定 100 万 pair views 时，联合模型 D 相对 rank-only 模型 C 的配对 ΔNLL。** 在同一条训练轨迹上保留 30 万 views 快照，用于判断教师的优势出现在哪个预算。a19d 与 a20d 的主选待属性实验结果确定。首轮采用标量均值辅助头，配对软标签排在第二轮。此前的组合草案保留了 H4c 设计依据及更多研究变体，本次实验的臂名、预算和执行顺序以本文为准。[组合研究草案](2026-11-26_d2v_three_gain_combination_plan.md)

## 1. 模型和已有证据

1. **输入与主干。** a19d 在 100 Hz piano roll 上使用 8 个基础通道、4 个 release、5 个 tempo/beat/bar 和 2 个 SV 通道。a20d 增加 1 个 kiai 通道。先做 D2V 自监督预训练。行为训练沿用对应的逐帧输入和预训练权重，按有效帧聚合窗口，再做 L2 归一化，得到每张图的 512 维表示 `z`。[属性消融](../d2v_attr_results.md) · [D2V 模型与池化](../../data2vec_main/README.md)
2. **E1 主头。** `d = ChartHead(z)`，对同玩家两张图计算 `BCEWithLogits(d_j − d_i, y)`。按现有代码，玩家在 i 上 best ACC 更高时 `y=1`，完全相同时 `y=0.5`。在 top-4 臂，更新 student 最上四个 Transformer block、最终 norm 和训练头。clean E1 在 H4 s1 相对同头冻结 ΔNLL 为 −0.02427，相对冻结线性 probe 为 −0.00441，后者的谱面聚类区间跨零。[E1 结果](../e1_fix_clean_results.md) · [排序训练实现](../../scripts/step2_chart_encoder.py)
3. **E3 辅助头。** 在每个行为划分的训练块内拟合 `mf_dot`，对每张训练图预测 64 名参考玩家的 loss，取均值后按训练图标准化为 `teacher_mean_z`。每个 batch 对出现的不同谱面各回归一次，目标为 `L = L_BT + 1.0 × MSE(SigHead(z), teacher_mean_z)`。推理只走主干和 `ChartHead`。E3 的 B1 已用这条梯度路径在 8ch top-4 上得到相对同期 rank-only 的 −0.01322。其预算上限为 30 万、允许早停，学习率也高于 clean E1。64 维 full 目标在每张图内先减均值，单独训练该目标不能回答“分歧在均值之外还有多少贡献”。[E3 结果](../e3_signature_results.md) · [E3 启动参数](../../scripts/slurm/behavior_e3_train.slurm) · [教师目标构造](../../scripts/step2_teacher_signature.py)

## 2. 固定实验矩阵

在查看 H4c 测试分数之前，将独立属性实验选定的版本、依据和配置写入 run manifest，记为 `ATTR`。选择待定时，先完成数据、代码和 8ch 基线；可以用 a19d 做技术烟测。B、C、D 必须使用同一份最终选定的属性 checkpoint。

| 臂 | H4c 预训练初始化 | 可训练部分 | 行为目标 | 对比 |
|---|---|---|---|---|
| A | 8ch | top-4 + 排序头 | rank | 原始 E1 在新划分的基线 |
| B | ATTR | 排序头，encoder 全冻结 | rank | C−B 给出同头微调的收益 |
| C | ATTR | top-4 + 排序头 | rank | C−A 给出微调条件下的属性收益 |
| D | ATTR | top-4 + 排序头 + 标量辅助头 | rank + mean | **D−C 给出教师的边际收益**，D−A 给出组合相对 8ch E1 的收益 |
| Linear | ATTR | 冻结全窗口内容向量上的线性 probe | rank | C、D 各自与实际可用的冻结方法比较 |

Linear 使用相同 ATTR checkpoint 抽取包含 H4c 训练和测试谱面的内容表，沿用 `step2_cm3p_rank.py` 的 train-only 线性路径，指定 `--model linear --extra-signals '' --lam 1e-3 --val-frac 0`。输出难度列命名为 `d`，按同一 test 图清单导出。此臂只需拟合一次；比较时列明其全窗口聚合与行为头的窗口设置。四臂的差值回答表中的条件效应；若后续要估计属性 × 教师交互，还需要另加 8ch + mean 臂。[冻结探针入口](../../scripts/step2_cm3p_rank.py) · [已有 H4 基线配方](../../scripts/slurm/behavior_h4_baselines.slurm)

## 3. H4c 数据与教师

- [ ] 从 `data/processed/step1_full_pairbest.parquet` 生成 H4 母表。使用固定 1,365 张 holdout ID，以 `player_id_base` 划分玩家，保持原 test 行和已有的 train/val 图划分。首轮用 s1，复核用 s2–s5。[H4 划分入口](../../scripts/step1_holdout_split.py) · [H4 留出 ID](../../data2vec_main/splits/holdout/eval_ids.txt)
- [ ] 实现 H4c 过滤。用 `data/processed/beatmap_meta_full.csv` 将**完整 holdout 清单**映射为 `beatmapset_id`。从 D 预训练池移除属于这些 set 的所有谱面；将行为 train/val 中属于这些 set 的行标记为 `dropped`。按原 H4c 约定，过滤后只在 val 出现的 base player 行也记为 dropped，单列数量。生成 `data2vec_main/splits/h4c/pretrain_ids.txt`、`data/processed/step1_h4c_s<K>.parquet` 和逐 seed QA JSON。[D 预训练清单](../../data2vec_main/splits/mapset_holdout/pretrain_ids.txt) · [H4c 定义和参考行数](2026-11-26_d2v_three_gain_combination_plan.md#31-h4c-协议定义h4--mapset-clean)
- [ ] 对当前数据快照，原 D 池与 holdout 直接重合 **1,030 张**；按 set 应从 **16,487** 张剔除 **3,720** 张，余 **12,767** 张。核对元数据覆盖、过滤前后 test 行身份及计数、预训练与 test 的 set 交集、train/val 与 test 的 set 和 base player 交集，以及 train 与 val 的图交集。预期交集均为空；测试行应与母表一致。按当前草案，s1 约有 54.6 万 train 行和 136,670 条 test 行。以清单和行身份校验解释数据版本差异。
- [ ] 每个 split seed 在独立目录运行教师。脚本在训练块内部留出保留实体词表的 `(base player, chart)` 对作 QA。保存参考玩家 ID、拟合数据和签名摘要；报告 `bias` 与 `mf_dot` 的 held-out rank-NLL、差值以及训练图目标覆盖。逐图检查 `teacher_mean_z` 唯一且有限，val/test 图不参与教师拟合、参考玩家选择或标准化。[教师拟合入口](../../scripts/step2_teacher_signature.py)

以下命令从仓库根目录运行。两条命令之间先完成上述 H4c 过滤。

```bash
python scripts/step1_holdout_split.py \
  --in data/processed/step1_full_pairbest.parquet \
  --holdout-ids data2vec_main/splits/holdout/eval_ids.txt \
  --out-prefix data/processed/step1_h4c_base --seeds 1 \
  --player-frac 0.6 --bins 5 --val-chart-frac 0.1

python scripts/step2_teacher_signature.py --fit \
  --train-table data/processed/step1_h4c_s1.parquet \
  --tag full --dim 8 --epochs 60 --device cpu \
  --reference-players 64 --min-pairs 30 --holdout-frac 0.2 --seed 0 \
  --out results/d2v_e1_e3/teacher/s1/signature.parquet \
  --json results/d2v_e1_e3/teacher/s1/signature.json
```

## 4. 代码改动和验收

| 工作项 | 实现位置和要求 | 验收方式 |
|---|---|---|
| 逐帧窗口 | 给行为 trainer 的 `ChartCache` 接入 D2V 的 `ChannelSpec`、`parse_attributes`、`build_attribute_window`，训练、训练内导出和独立评分都使用同一构造逻辑 | 在同一张含 LN、SV 变化和 kiai 的谱面，按相同起点逐元素对齐 8/19/20ch 窗口及有效长度，覆盖跨变化点及带 padding 的尾窗 |
| 权重与配置 | 预训练加载、微调保存、`--score-only` 重载均使用 checkpoint 对应的 cfg 和通道顺序。核对 cfg、输入和首层卷积的通道数，兼容旧 8ch checkpoint 的配置回退 | 新进程重载后对同图重复评分两次，图集一致、最大分差 ≤ 1e-6。属性版本或首层不匹配能明确报错 |
| 中途快照 | 给同一次 1M 运行加按累计 pair views 的快照入口，建议 `--snapshot-pair-views 300000`。成功更新跨过阈值时原子保存一次，继续训练；1M 用 `last.pt`。在 manifest 记录两个实际 views、step 和权重 SHA | 用小阈值验证快照只写一次、末权重独立，开启快照不改变之后的样本序列和最终预测。若实现断点续跑，一并恢复 sampler 的 NumPy generator 和 Torch CPU/CUDA RNG |
| 目标与参数更新 | 复用 `--task teacher --aux mean --teacher-dim 1 --teacher-weight 1.0`。C 和 D 对齐主头初始化、样本、窗口及顺序；置换教师值使用独立 RNG | 小批量检查 C/D 的图对和窗口一致，D 的两个 loss 都有限，辅助项能给顶部 student 层产生梯度。核对 B 的 encoder 权重固定，C/D 的卷积和低层权重固定 |

参考当前实现和回归入口。[行为训练与评分](../../scripts/step2_chart_encoder.py) · [属性窗口](../../data2vec_main/d2v_main/data.py) · [checkpoint 配置恢复示例](../../data2vec_main/d2v_main/extract.py) · [属性测试](../../data2vec_main/scripts/test_attribute_channels.py) · [E1 回归测试](../../scripts/test_e1_fix.py)

## 5. 运行顺序

1. **预训练。** 在同一 H4c 清单上，从零训练 8ch 和最终选定的 ATTR 各一份。使用 `audio_style_base.yaml` 与对应的 `audio_style_a19.yaml` 或 `audio_style_a20.yaml`，模型 seed 0、20 epochs、batch 16。保存清单 hash、实际读取的图数、配置和 checkpoint hash。正式四臂共用这两份初始化。已有 D checkpoint 可用于其原生 set-P4 的技术烟测。[预训练入口](../../data2vec_main/d2v_main/train.py) · [8ch](../../data2vec_main/configs/audio_style_base.yaml) · [a19d](../../data2vec_main/configs/audio_style_a19.yaml) · [a20d](../../data2vec_main/configs/audio_style_a20.yaml)
2. **行为训练。** s1 的 A/B/C/D 分别从表中对应预训练权重开始，各连续训练到 1M。公共配置采用 clean E1：16 秒、100 Hz、每图 4 个随机训练窗、评测至多前 24 窗、每 batch 4 名玩家 × 至多 6 图、encoder/head LR 为 5e-5/5e-4、模型 seed 0、bf16、`--patience 0 --export-checkpoint last`。A/C/D 用 `--freeze topk --unfreeze-blocks 4`，B 用 `--freeze all`。记录实际有效 views 和跳过的更新。四臂均跑完两个预算，再解读 test 结果。[clean E1 参数](../../scripts/slurm/behavior_e1_fix_train.slurm)
3. **导出。** 每臂在 300k 快照和 1M 最终点分别用 `--task rank --score-only --checkpoint <文件> --repeat-eval 2`，加载主干和排序头即可给 D 评分。训练目录使用 `runs/d2v_e1_e3/h4c/<ATTR>/train/<arm>/s<K>/`。评分目录使用 `runs/d2v_e1_e3/h4c/<ATTR>/<300k或1m>/<arm>/s<K>/`，各自保存 `d_test.parquet`、`d_val.parquet`、`score_metrics.json`。对每个输出核对 `beatmap_id` 唯一、分数有限、test ID 集合一致。
4. **对照与复核。** 若 s1 在 1M 的 D−C 点估计为负，将方向视为复核线索。用独立随机种子在训练谱面之间置换标量 `teacher_mean_z`，其余参数与 D 相同，运行 s1 的 Placebo 臂并配对比较 D−Placebo、Placebo−C。再用 s2–s5 复核 C、D，每个 seed 重建自己的教师，预训练和模型 seed 固定。历史 E3 的 `--aux shuffled` 置换的是 64 维目标，标量对照应以 `--aux mean` 加置换后的表运行。若 s1 在 1M 没有优势，仍交付完整四臂和两个预算的结果，按区间宽度说明不确定性。

下面给出 s1 的 D 臂命令，供编写作业脚本。先设置 `ATTR=a19d` 或 `ATTR=a20d`。其中 `--snapshot-pair-views` 和文件名 `views_300000.pt` 是第 4 节要实现的接口。预训练命令每个 backbone 只运行一次；8ch 控制使用同一命令搭配 `audio_style_base.yaml` 和独立输出目录。

```bash
case "${ATTR:?请先设置属性版本}" in
  a19d) cfg=data2vec_main/configs/audio_style_a19.yaml ;;
  a20d) cfg=data2vec_main/configs/audio_style_a20.yaml ;;
  *) exit 2 ;;
esac
ssl_dir="runs/d2v_e1_e3/h4c/pretrain/${ATTR}"
arm_dir="runs/d2v_e1_e3/h4c/${ATTR}/train/D/s1"

PYTHONPATH=data2vec_main python -m d2v_main.train --config "${cfg}" \
  --ids-file data2vec_main/splits/h4c/pretrain_ids.txt --osu-dir data/osu_cache \
  --epochs 20 --batch-size 16 --seed 0 --device cuda --out-dir "${ssl_dir}"

python scripts/step2_chart_encoder.py --task teacher --aux mean \
  --teacher-dim 1 --teacher-weight 1.0 \
  --teacher-signature results/d2v_e1_e3/teacher/s1/signature.parquet \
  --init d2v --config "${cfg}" --ckpt "${ssl_dir}/checkpoints/last.pt" \
  --freeze topk --unfreeze-blocks 4 --split-table data/processed/step1_h4c_s1.parquet \
  --window-sec 16 --frame-hz 100 --windows-per-chart 4 --max-windows 24 \
  --players-per-batch 4 --charts-per-player 6 --pair-views 1000000 \
  --snapshot-pair-views 300000 --patience 0 --export-checkpoint last \
  --eval-every 2000 --save-every 1000 --lr-encoder 5e-5 --lr-head 5e-4 \
  --bf16 --device cuda --seed 0 --out-dir "${arm_dir}"

for budget in 300k 1m; do
  ckpt="${arm_dir}/last.pt"
  if [[ "${budget}" == 300k ]]; then ckpt="${arm_dir}/views_300000.pt"; fi
  python scripts/step2_chart_encoder.py --task rank --score-only --config "${cfg}" \
    --checkpoint "${ckpt}" --split-table data/processed/step1_h4c_s1.parquet \
    --max-windows 24 --repeat-eval 2 --device cuda --seed 0 \
    --out-dir "runs/d2v_e1_e3/h4c/${ATTR}/${budget}/D/s1"
done
```

## 6. 评测与交付

主指标为同一 test 图集、同一 strict pair 集和同一 ceiling 上的每比较 rank-NLL，差值为前臂减后臂，负值为改善。每个 split seed 共用其专属 ceiling cache，按玩家和谱面分别作 2,000 次配对 bootstrap，报告两个 95% 区间。另列 `captured_strict`、`n_strict`、图数和预测覆盖。沿用 E1/E3 runner 的 linear link 及 `--ceiling-fit all` 口径；该 NLL 用于与历史协议一致的排序评估。[多臂评测](../../scripts/behavior_arm_eval.py) · [配对差](../../scripts/rank_paired_delta.py)

评分目录按第 5 节组织后，以下命令可直接评估四臂。将 `ATTR` 设置为实验选定版本。Linear 的预测按同一格式放入 1m 目录后，在该预算追加 `C:Linear,D:Linear` 对比。

```bash
for budget in 300k 1m; do
  python scripts/behavior_arm_eval.py \
    --runs "runs/d2v_e1_e3/h4c/${ATTR:?请先设置属性版本}/${budget}" \
    --split-table data/processed/step1_h4c_s1.parquet --split-seed 1 \
    --arms A,B,C,D --pairs D:C,C:B,C:A,D:A \
    --bootstrap 2000 --seed 0 --cache-dir results/d2v_e1_e3/h4c/cache/s1 \
    --out-dir "results/d2v_e1_e3/h4c/${ATTR}/${budget}/s1"
done
```

执行 agent 将汇总写入 `docs/d2v_e1_e3_results.md`，至少交付以下内容：

- **主表**按预算、seed、臂列出 NLL 和配对差。优先解释 1M 的 D−C；若两个区间上界均低于零，可写“该划分上支持最终预算增益”。如果只在 300k 领先、1M 区间仍容纳有意义的收益，则写“早期有优势，最终收益未确定”。需要断言两种预算的收益本身有变化时，在相同玩家或谱面重采样下计算 `(D−C)₁ₘ − (D−C)₃₀₀ₖ` 的区间。
- **多 seed 与对照**逐 seed 列出 Δ、均值、标准差、方向计数和两类区间。报告真实教师相对标量置换的差。H4c 测试歌曲固定，重复玩家划分回答的是该歌曲集上的玩家划分稳健性。
- **复现信息**附实际启动命令、代码版本、backbone 选择依据、split 和 checkpoint hash、教师 QA、快照实际 views、按臂导出路径、异常与缺失产物。将对历史 H4 或 set-P4 数字的描述与 H4c 内配对结果分别标明。

## 7. 第二轮可选实验：同一排序分数上的教师软标签

完成首轮后，如需检验教师直接监督排序分数的效果，只增加一臂 Soft。沿用 C 的 backbone、训练图对和预算，取训练图的原始 `teacher_mean` 为 `t`。在训练块内部的教师留出观测中，用同一玩家两张均被留出的图组成比较，拟合一个正温度 `T`，随教师签名保存并固定。生成 `p_T = sigmoid((t_j − t_i) / T)`，方向与 E1 的 `y` 一致。首个对照预设 `y_mix = 0.5 × y + 0.5 × p_T`，用 `BCEWithLogits(d_j − d_i, y_mix)` 训练单一排序头。检查交换 i/j 时软目标和为 1，温度和标签混合权重均在读取 H4c test 分数前固定。

在相同 pair 集报告 Soft−C 和 Soft−D，分别回答软监督的增益及其与标量辅助头方法的差异。首轮四臂及结果报告可独立完成。[配对蒸馏研究草案](2026-11-26_d2v_three_gain_combination_plan.md#b3-推荐做法配对级软标签蒸馏p1)
