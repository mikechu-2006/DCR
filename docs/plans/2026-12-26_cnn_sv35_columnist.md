# Columnist 在 P4/SV35 test 上的排序表现

2026-12-26 · [文献检查](2026-12-26_literature_check.md) · [H60 收口](2026-12-26_cnn_sv35_finalization.md)

## 问题与方法

Columnist 是 2026-11-08 发布的 osu!mania 4K 图表基础模型（[GitHub](https://github.com/Kominaru/columnist) · [模型卡](https://huggingface.co/Quenlla/columnist)）。它的难度头在星级差、赛事轮次和变速配对样本上训练，不使用玩家成绩比较；输入包含可见 SV。这里用它的 `joint_plain.final.pt` 和 `calibration_joint_plain.json` 给出整谱难度，检查它能否预测 P4/SV35 test 中同一玩家的成绩方向。

推理在 27 号机（主机名 `bld`，RTX 3090，torch 2.5.1+cu121）完成，模型和推理代码从 Hugging Face 的 `joint/` 目录获取，checkpoint SHA-256 为 `85d4d7c1cdb85894afc504065c8bfaa73d3fe5c04b6574de80810278b1f8245e`。1,292 张 test 谱全部可读取，Columnist 可评分 1,287 张，1,287 张耗时约 16 秒。未评分的 5 张是 1103146、3260298、3485740、4478041、5716294：它们的星级约 0.59–1.05，行数只有 21–45；Columnist 要求至少 50 个音符且至少 64 行，按模型限制排除。全部 1,292 张上的 H60、Sunny 和官方 star 指标与 1,287 张几乎相同（下表脚注）。

评测采用项目口径：P4/SV35 test 的 record 加权比较，方向准确率（ACC）和记录加权谱内 Spearman `ρ_lw`（每个玩家时段至少 10 张谱，按谱数加权）。Columnist 的难度只取原始分数；对这两个排序指标，线性星级校准不影响结果。排名分数越高表示越难。使用 1,287 张共有谱、787,673 对比较；对照为三种子 H60（S24 终点的原始 d 平均）、旧 DCR、Sunny 与官方 star rating。

## 结果

1,287 张谱、787,673 对比较：

| 方法 | ACC ↑ | ρ_lw ↑ |
|---|---:|---:|
| H60（S24，三种子原始 d 平均） | **77.292%** | **0.6974** |
| Sunny | 74.738% | 0.6432 |
| DCR（旧 transformer） | 74.735% | 0.6557 |
| Columnist | 71.411% | 0.5694 |
| 官方 star rating | 65.138% | 0.4134 |

差值为前者减后者；方括号是固定模型、固定谱池、2,000 次账号配对重抽的 95% 区间（ACC 单位为百分点）：

| 对比 | ACC 差 | ρ_lw 差 |
|---|---:|---:|
| Columnist − Sunny | −3.327 [−3.550, −3.113] | −0.0738 [−0.0793, −0.0683] |
| Columnist − 官方 Star | +6.272 [+6.029, +6.520] | +0.1559 [+0.1495, +0.1624] |
| Columnist − H60 | −5.881 [−6.117, −5.648] | −0.1281 [−0.1337, −0.1224] |
| Columnist − DCR | −3.325 [−3.582, −3.081] | −0.0864 [−0.0925, −0.0804] |
| H60 − Sunny | +2.554 [+2.367, +2.741] | +0.0543 [+0.0506, +0.0581] |
| H60 − 官方 Star | +12.153 [+11.852, +12.477] | +0.2840 [+0.2751, +0.2922] |

结论：Columnist 的排序显著高于官方 star rating，但显著低于 Sunny、旧 DCR 和 H60。它的内容难度不能替代基于玩家成绩的模型。

## 训练数据重叠与稳健性

Columnist 的公开标签数据（[charts.csv](https://huggingface.co/datasets/Quenlla/columnist-data)）包含 10,205 张谱；与当前 1,287 张共有 test 谱重叠 564 张（43.8%）。Columnist 的 62,161 张无标签预训练谱列表没有公开发布，所以即使排除公开标签，也不能证明这些谱没有参与预训练。它还在训练中使用星级差配对，因此与官方 Star 的比较本身带有目标上的同源性。

作为敏感性检查，只看不在 Columnist 公开标签集内的 723 张谱、76,839 对比较：

| 方法 | ACC ↑ | ρ_lw ↑ |
|---|---:|---:|
| H60 | 77.026% | 0.6858 |
| Sunny | 74.791% | 0.6372 |
| DCR | 73.668% | 0.6314 |
| Columnist | 71.944% | 0.5776 |
| 官方 star rating | 65.285% | 0.3986 |

Columnist 在该子集上仍低于 Sunny、DCR 和 H60，高于官方 Star；差异方向与全量一致（Columnist − Sunny ACC −2.847 [−3.458, −2.245] 个百分点；Columnist − H60 −5.082 [−5.628, −4.527] 个百分点；Columnist − Star +6.659 [5.901, 7.363] 个百分点）。公开标签重叠没有解释它的排序位置，但预训练重叠仍未排除，因此这仍不是一套完全干净的外测基准。

## 解释与建议

- Columnist 是内容/星级难度模型，不是玩家行为模型；它使用 SV，而当前任务按 SV35 定义排除 SV，H60 也不看 SV。
- 结果支持把 Columnist 作为 related work 和内容监督的参照，但不应把它当成与 H60/Sunny 同类的干净玩家行为基线；主结果不变。
- 如果论文要报告它，建议按上表给出 ACC 与 ρ_lw，并注明：1,287/1,292 的覆盖、5 张低星级短谱被模型拒收、公开标签重叠 564 张、预训练列表不公开、使用 SV、训练目标是星级/赛事顺序而非玩家成绩。
- 不需要为了这个比较重训 H60 或修改主结果；本次没有新增模型训练。

## 论文中的定位（2026-12-26 决定）

- Columnist 的 shipped difficulty head（随模型发布的难度头）取代 CM3P 作为主表中的“现有 DL 难度方法”完整系统基线；它是内容/社区/星级监督，不是玩家行为模型。
- CM3P 保留为“冻结内容特征 + 行为读出”的对照，放附录或行为微调消融；如果论文仍主张行为微调有效，这个对照不能删。
- 不使用“DL 方法普遍强于规则方法”的表述：Columnist 低于 Sunny 就是反例。论文的结论应限定为本文的 H60 同时超过 Sunny 和当前内容/星级 DL 方法。
- Columnist 按模型发布引用（非同行评审论文），并标注 SV 输入、公开标签重叠、预训练列表不公开、5 张不可评分谱。
- 如果版面允许，Columnist 与 CM3P 都保留；若只保留一个现有 DL 方法，主表用 Columnist，CM3P 进附录。不要静默删掉旧 CM3P+metadata/ratings 等可能更强的完整系统；若它在新协议下仍更强，需保留或说明输入差异。
- 可选后续：使用 Columnist encoder/embedding 加同一个行为读出，才是 CM3P 的同角色升级；本次没有跑。
- [related work](../../report/paper/sections/02_related_work.tex) 和 [refs.bib](../../report/refs.bib) 已补入 Columnist（2026-12-26）。
- 旧报告的主结果表仍是原 fixed180 协议，没有替换；Columnist 的 71.411% 等数字来自 P4/SV35 test，不能直接与旧表混列。新的 H60 主表按上述定位处理。

## 产物

- [evaluation.json](../../runs/cnn_p4_sv35/columnist/evaluation.json)：全部子集、点估计和账号区间
- [test_scores.csv](../../runs/cnn_p4_sv35/columnist/test_scores.csv)：Columnist 难度和线性星级
- [meta.json](../../runs/cnn_p4_sv35/columnist/meta.json)：主机、GPU、checkpoint/脚本/ID 哈希、缺失谱
- [columnist_charts.csv](../../runs/cnn_p4_sv35/columnist/columnist_charts.csv)：用于重叠检查的 Columnist 公开标签表
- [推理脚本](../../scripts/cnn_sv35_columnist_score.py) · [评测脚本](../../scripts/cnn_sv35_columnist_eval.py)

8 个模型/代码文件位于 27 号机仓库的 `runs/cnn_p4_sv35/columnist/model/`；本地同一目录保留了副本。没有把权重写入 git。全部 1,292 张上的 H60/Sunny/Star/DCR 读数为 H60 77.292%/0.6974、Sunny 74.741%/0.6432、Star 65.147%/0.4136、DCR 74.738%/0.6558；它们与 1,287 张共有谱的差异均不超过 0.01 个百分点或 0.0002 `ρ_lw`。
