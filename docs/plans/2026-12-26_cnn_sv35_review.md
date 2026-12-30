# H60 收口复核、文献补查与投稿风险

2026-12-26 · [主结果收口](2026-12-26_cnn_sv35_finalization.md) · [文献检查](2026-12-26_literature_check.md) · [Columnist 评测](2026-12-26_cnn_sv35_columnist.md) · [实验索引](../cnn_experiments.md)

**保留 H60 + S24 和现有划分。** 现有实验足以回答在原速 4K、A995/SV35 总体内，能否给未见玩家游玩的未见谱面集排序。H60 相对 Sunny 的优势对本次谱池扰动和作者、歌曲子集较稳定。H60 与 A2-160 的细小差距则随测试谱的构成变化。无需为这些检查重划、重训或追加 Oracle。

第 1 节复核已有结果，第 2–3 节是冻结模型的回顾性检查，第 4–5 节记录指标取舍和清洗目的。原测试集在历史开发中已多次查看，各分区覆盖的年份有重叠。本文不主张未来泛化，也没有在测试集重拟合参数或重选模型。

## 1. 已完成的实验与主结果

对照 [S24 结构矩阵](2026-12-23_cnn_sv35_front_scales.md)、[query decoder](2026-12-24_cnn_sv35_front_query.md) 和 [局部跳连](2026-12-25_cnn_sv35_front_skip.md) 的四份终点评测清单，按配置和种子去重，共 17 种配置、51 个训练终点。逐一核对了 `final.pt` 和 `val_scores.csv` 的 SHA-256。只有 H60 和 A2-160 在这批结构比较中补做了测试。复核使用保存的逐谱预测，未重新执行模型前向。

H60 使用原速 4K、固定 180 天、A995/SV35，训练集按清洗 C 保留 235,392 条记录。采用跨玩家 Oracle λ=1 抽样、S24 预热、长条头尾各半、平方聚合 a=0.4、BT 训练和逐谱尺度 u。网络不输入 SV，OD 仅用于读出。每网约 90 万对，先分别平均种子 0、1、2 的 d 和 u，再计算概率。验证成绩采用按谱面集五折的折外校准。测试时全量与跨线各自锁定完整验证集拟合的 β 和 ε。

| 分区 | 全量比较对 | 全量 NLL ↓ | 方向 ACC ↑ | 跨线比较对 | 跨线 NLL ↓ | 跨线 ACC ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 验证 | 117,450 | 0.486315 | 77.363% | 40,296 | 0.349358 | 85.868% |
| 测试 | 788,061 | 0.481317 | 77.292% | 288,509 | 0.316717 | 87.043% |

全量测试的三个单网 NLL 分别为 0.484250、0.482957、0.486131，均值 0.484446，单网平均 ACC 为 77.068%。集成降低 NLL 约 0.00313。A2-160 的三网集成验证 NLL 为 0.486125，测试为 0.481785。相对 H60 的验证差为 −0.000190，账号配对区间为 [−0.000650, +0.000228]。这一验证结果不足以替换原定 H60。

**外部系统比较**采用 1,287 张共有谱、787,673 对。Columnist 无法为 5 张短谱评分。下面的旧 DCR 使用原双尺度基础分数，未叠加元数据和外部评分。

| 方法 | 方向 ACC ↑ | ρ_lw ↑ |
|---|---:|---:|
| H60 + S24 | **77.292%** | **0.6974** |
| Sunny | 74.738% | 0.6432 |
| 旧 DCR | 74.735% | 0.6557 |
| Columnist 发布版难度头 | 71.411% | 0.5694 |
| 官方 Star | 65.138% | 0.4134 |

方向 ACC 指模型排出的难易方向与同玩家时段两条最佳成绩的方向一致的比例。ρ_lw 在每个至少有 10 张可评分谱的玩家时段内计算 Spearman，再按谱数加权。完整 1,292 张谱上 Sunny 为 74.741%，所以 H60 的优势在全量和共有谱上分别为 2.551 和 2.554 个百分点。下文 pp 均表示百分点，差值由未舍入的数据计算。

## 2. 固定模型后，结论对测试样本有多敏感

全量测试含 4,266 个可比较账号、10,805 个可比较时段、1,292 张谱、1,079 个谱面集。788,061 条比较中只有 194,841 种无序谱面对。同一账号和同一谱面会重复出现。

| 全量测试的配对差 | 点估计 | 账号重抽 95% 区间 | 谱面集重抽 95% 范围 |
|---|---:|---:|---:|
| H60 − Sunny，方向 ACC（pp） | +2.551 | [+2.372, +2.740] | **[+1.812, +3.398]** |
| A2-160 − H60，NLL | +0.000468 | [+0.000237, +0.000695] | **[−0.000562, +0.001598]** |

### 2.1 从哪里抽，权重怎样变

**两列都只在原 P4/SV35 test 内抽。** 固定三个训练种子、预测、验证集校准参数。每一轮给两个模型用完全相同的样本，再相减。两列各做 2,000 次，取配对差的 2.5% 和 97.5% 分位数。

- **按账号抽**。从 4,266 个可比较账号有放回抽 4,266 个，账号下所有时段、记录和比较一起复制。每个时段的谱数不变，可以直接沿用原权重。复用 [account_intervals](../../scripts/cnn_sv35_length.py#L159)，种子 20261216。该区间只覆盖固定谱池下的账号抽样波动，不能据此断定它低估了某个已知的总体误差。
- **按谱面集抽**。从测试的 1,079 个谱面集有放回抽 1,079 次，种子 20261226，其中 1,076 个集有实际比较。若集 g 出现 m_g 次，跨集比较的原权重乘 m_g × m_h，同集比较只随该集整体复制 m_g 次，最后除以新权重和。只改变已经观测到的比较的贡献，不虚构玩家没打过的成绩。

例如一个时段有来自四个不同集的 A、B、C、D 四张谱。原来每对重 2/(4−1) = 2/3，六对合计 4。若某轮集 A 抽到两次、B 和 C 各一次、D 零次，AB、AC 各重 4/3，BC 重 2/3，涉及 D 的全部归零。AB 和 AC 各有两种集副本组合，BC 只有一种。这个时段的总权重变成 10/3，A 与 B、C 的贡献也不再相等。

这样做保留了每条原比较在主指标里的基础权重，可以检查哪些结论依赖原谱面集的构成。它不保证删谱后仍每条记录等权，因此表中第二列重抽结果仅作敏感性范围。它未模拟玩家在新曲库中如何选谱，也未覆盖账号和谱面集联合抽样、换训练集或重新训练的波动。

### 2.2 直接删谱后重新计算 record 权重

另做 500 次配对检查，每轮从 test 的 1,079 个集里**无放回保留 863 个集**，种子 20261226。每轮用同一子集算两遍。第一遍仅保留原来两端都在的比较及其权重。第二遍按时段重数剩余谱数 n′，少于两张不构对，每对改为 2/(n′−1)。例如上面的时段若只留下 A、B、C，则每对从 2/3 变为 1，合计从 2 变为 3。两种算法会改变不同时段之间的相对贡献。

| 子集计权 | H60 − Sunny 的 ACC 差中位数 [中间 95%]，pp | A2-160 − H60 的 NLL 差中位数 [中间 95%] |
|---|---:|---:|
| 沿用原比较权重 | +2.555 [+2.109, +2.932] | +0.000473 [−0.000024, +0.000953] |
| 按剩余谱数重算 | +2.555 [+2.110, +2.906] | +0.000478 [−0.000023, +0.000985] |

两种计权下，H60 对 Sunny 的 ACC 优势在全部 500 轮均为正，A2-160 和 H60 的 NLL 胜负均有反转。这里的 95% 描述 500 个高度重叠的子集，不能当成独立新测试集的置信区间，也不能和 2.1 的有放回重抽直接比宽度。正文可保留账号区间，另报删谱重计权的稳健性。只有要估计从头换训练数据的影响，才需要重复划分并重训。

逐个剔除单个谱面集后，H60 相对 Sunny 的 ACC 优势为 +2.288 至 +2.676 pp。按原比较的端点权重排除最热门的约 100 张谱及其所有相关比较后，保留 250,456 对，H60 和 Sunny 分别为 75.470% 和 72.694%。这些检查支持整体排序优势，同时提醒读者谨慎解释千分之一以内的结构差距。

## 3. Columnist 重叠与制谱者重叠

### 3.1 同一谱面集的兄弟难度

[原评测](../../scripts/cnn_sv35_columnist_eval.py#L90)按谱面 ID 排除公开标签重叠。考虑到同集其他难度可以共享歌曲和编排，本次额外按公开标签表中 4K 谱的 `beatmapset_id` 排除。所有子集只保留两端均合格的比较，直接使用全量测试的原始 record 权重。权重占比的分母为全量 788,061 对的权重和。

| 测试范围 | 谱数 | 比较对 | 权重占比 | H60 ACC | Sunny ACC | Columnist ACC |
|---|---:|---:|---:|---:|---:|---:|
| 共有谱 | 1,287 | 787,673 | 99.939% | 77.292% | 74.738% | 71.411% |
| 排除同 ID | 723 | 76,839 | 9.942% | 77.026% | 74.791% | 71.944% |
| 排除同谱面集 | 378 | 14,461 | 1.894% | 77.181% | 73.728% | 72.878% |

按 ID 排除后仍有 345 张谱与公开 4K 标签谱同集。进一步排除后，H60 − Columnist 为 **+4.303 pp**，账号区间 [+2.986, +5.484]。Sunny − Columnist 为 **+0.850 pp**，区间 [−0.661, +2.213]。后一项在此子集上无法确认。子集仅含 1,755 个可比较账号，满足 ρ_lw 长度条件的时段从 3,266 个降为 36 个，不宜依赖该子集的相关系数得出强结论。

本地 [公开标签表](../../runs/cnn_p4_sv35/columnist/columnist_charts.csv) 含 10,205 张各键数谱，其中 4K 有 8,454 个唯一 ID。[发布模型配置](../../runs/cnn_p4_sv35/columnist/model/config.json) 写明微调使用 8,453 张。公开标签表只能近似标记可能的训练重叠，无标签预训练名单仍未核实。本次未能重新访问[在线模型卡](https://huggingface.co/Quenlla/columnist)，上述核查基于本地发布文件及[原评测记录](2026-12-26_cnn_sv35_columnist.md)。子集的分布也发生了变化，不能据此估计训练重叠的因果影响。

### 3.2 未见谱面集与未见作者

使用 `beatmap_meta_full.csv` 的 `mapper_id` 对照[清洗 C 训练表](../../dcr/cnn_p4_period_c.py)，1,292 张测试谱中有 1,137 张（88.0%）的作者在训练表中出现过。模型不接收作者 ID，仍可能利用重复出现的排列或制谱习惯。

只保留两端作者都未出现在清洗 C 训练表中的比较，剩下 16,816 对，占原权重 2.451%。H60 为 78.512%，Sunny 为 76.257%，差 **+2.255 pp**，账号区间 [+1.253, +3.213]。这个结果支持该子集上的排序优势。作者字段无法完整表示合作制谱，作者不同也不保证风格不同，正文应把泛化声明限定在实际划分的层级。

### 3.3 需要额外隔离作者或歌曲吗

主评测保留账号与谱面集双留出。作者重复本身不违反该任务，H60 不读作者、歌名或音频。针对同曲异谱和既有制谱习惯的疑问，另用更严格的参照池检查。参照池包含 P4/SV35 的全部 train 和 val 谱，包括清洗前的训练谱，共 12,814 张。与 3.2 的清洗后训练表口径不同。

核对全部 14,106 张本地 .osu 文件与清单的校验值。将 Artist 和 Title 分别做 NFKC 归一、大小写折叠与空白合并，两者都相同才算同曲。以下仅保留测试比较的两端都符合条件的记录，仍按原全量比较权重计分。

| 相对 train ∪ val 未见 | 测试谱数 | 比较对 | 权重占比 | H60 ACC | Sunny ACC | 差值及账号 95% 区间，pp |
|---|---:|---:|---:|---:|---:|---:|
| 艺人和曲名组合 | 1,108 | 515,742 | 64.222% | 76.662% | 73.714% | +2.948 [+2.716, +3.158] |
| 制谱者 ID | 142 | 16,531 | 2.405% | 78.354% | 76.121% | +2.233 [+1.241, +3.245] |
| 上述两项都未见 | 119 | 9,647 | 1.460% | 80.388% | 77.556% | +2.832 [+1.606, +4.235] |

精确文本匹配可能漏掉别名、不同剪辑和转写差异，也可能合并同名版本。没有用音频做身份核验。各行玩家和谱型构成不同，不能用行间分差估计作者或同曲重复带来的因果效应。当前结果支持保留主划分。若今后要专门比较未见作者或新歌曲的泛化能力，可独立设计按作者或歌曲分组的评测，优先对冻结模型使用新数据。

## 4. 96.5% 跨线的汇报范围

保留预先定义的全部跨线比较。87.043% 表示在同一时段恰有一张谱的平滑最佳准度达到 96.5% 时，H60 将另一张排得更难的加权比例。它不能直接解释为通过段位的概率或相邻段位的区分能力。两端都接近门槛的事后切片不列入论文和本次结果表。按观察成绩截窄差距会改变比较难度，仅凭该切片的排序表现无法推断独立 Oracle 的上限。

## 5. 清洗 C 的目标与证据

**设计目标是减少模型在不同训练种子之间的波动。** 清洗 C 用冻结 HA50 三种子均分计算难度差距，按反转对构造 S₅，只移除 S₅ > 120 的 707 个训练时段。保留原验证和测试总体。这是基于参考模型的稳健训练策略，不对被删时段逐一作真实性判断。

[Factor50 的验证明细](../../runs/cnn_p4_sv35/factor50/validation.json)允许固定抽样方式，比较清洗前后三个单网在全量验证上的样本标准差（ddof=1）。统一使用 BT+u 训练和自由 ε 折外校准，预算约 50 万对。

| 抽样与 [Factor50 行号](2026-12-21_cnn_sv35_factor50.md) | NLL 标准差，清洗前 → 后 | ACC 标准差，pp，清洗前 → 后 |
|---|---:|---:|
| 普通抽样，A → B | 0.005762 → 0.006427 | 0.381 → 0.517 |
| Oracle λ=1，C → D | 0.004689 → 0.005517 | 0.283 → 0.271 |

只有三个种子，硬件也有差异。当前证据不足以断言清洗稳定降低方差，不能把 50 万对的对照外推成最终 90 万对的效果。逐谱预测分歧、单网指标波动和三网集成收益也应分别解释。参考模型可能高估少数玩家擅长的谱型，这一潜在选择偏差尚未验证。

## 6. 文献补查与论文定位

[原文献检查](2026-12-26_literature_check.md)覆盖 2026-11-26 至 12-26。本次把检索扩展到更早的音游系统和日文研究。下列工作限制了“首次用真实玩家表现训练可对新谱评分的模型”这类宽泛主张。

| 先例与来源 | 已有做法 | 与本项目的区别 |
|---|---|---|
| BeatLeader [PPv3.6](https://beatleader.wiki/ranking/update3-6)、[PPv4](https://beatleader.wiki/ranking/update4) | 3.6 说明 Acc AI 使用多个排行榜的真实成绩训练。4.0 说明基础评分可由谱面计算，后续另按实际成绩调整 | Beat Saber 社区系统。两版文档各自支持不同环节，未据此确认与 H60 相同的成对监督或双留出协议 |
| [Yang, 2010, Modeling Player Performance in Rhythm Games](https://graphics.stanford.edu/~lfyg/rhythm.pdf) | 从游玩中的失误估计局部音符模式的失误率，提出据此预测片段难度和歌曲排序 | 关注个人技能建模与练习，文中仍将深入用户研究列为后续工作 |
| [Manabe 与 Katsuma，2024，IPSJ 关西支部大会 G-41](https://kansai.ipsj.or.jp/guide/pages/proceedings/2024IPSJkansai_proceeding/pdf/G-41.pdf) | 以一名 beatmania IIDX 玩家的 107 个视频提取局部表现，按一秒窗口回归得分并汇总 | 针对个人表现，提供了局部监督的先例。其五折验证不等同于玩家与谱面集双留出 |

**Yang 的局部失误模型。** 原文将同时出现的和弦当作一个事件，把玩家按键与谱面对齐后标记漏键。实现使用一阶马尔可夫模型，按频数估计给定前一事件和当前事件的漏键概率。它能给特定玩家的新谱片段着色，也能用来挑选容易出错的练习。只看相邻事件会混合不同长上下文的风险，直接加长历史又会使样本稀疏。作者提出使用可变阶模型，尚未系统验证练习效果。H60 的训练标签来自整谱成绩比较，内部局部分数没有同样的逐键失误监督。

**Manabe 与 Katsuma 的单人研究。** 第 5.1 节明确为一名玩家的 107 个视频。按一秒分窗得到 12,431 个局部样本，用谱面特征回归该玩家的窗口 EX 分数，支持向量回归的五折平均测试 R² 为 0.888。局部得分也受音符数影响，且作者发现视频与谱面错位会降低拟合质量。研究的价值在于展示如何提取并对齐个人局部监督。窗口数量无法替代玩家数量，该实验不能验证跨玩家泛化。

**建议将论文贡献限定为以下组合。** 从大规模真实游玩记录中构造同一玩家时段内的成对监督，训练可直接读取谱面内容和 OD 的难度函数。推理无需目标谱成绩或玩家历史。在玩家和谱面集同时留出的条件下，系统比较训练配方、结构与外部评分方法。

本轮检索未发现完整复现上述组合的新工作，检索范围不足以证明绝对首次性。Columnist 适合作为已发布的内容监督系统，CM3P 加行为读出回答另一项迁移问题。两者应分别标明训练信号、输入和潜在训练重叠。

## 7. 投稿前的处理顺序

1. **先修正两处记录。** [收口记录第 44 行](2026-12-26_cnn_sv35_finalization.md#L44)把集成增益计入单网差距。旧单网 0.5030 → 新单网 β-only 0.4894 → 新单网 β+ε 0.4844 → 三网集成 0.4813。相邻降幅约为 0.0136、0.0050、0.0031。前两段合计 0.0186，最后一段单列。第一段同时改变多项设置，不能单独归因于架构。[第 55 行](2026-12-26_cnn_sv35_finalization.md#L55)应注明 H60 与 A2-160 均查看过测试结果，结构选择依据验证集。
2. **再统一论文主线。** [相关工作](../../report/paper/sections/02_related_work.tex)已增加 Columnist 和 BeatLeader，[方法](../../report/paper/sections/04_methodology.tex)和[实验](../../report/paper/sections/05_experiments.tex)仍以旧 DCR 为主。更新时将旧 fixed180 与 P4/SV35 分表，补充账号区间、删谱重计权、Columnist 同集排除以及作者和歌曲子集。
3. **按主张决定后续验证。** 清洗 C 按降低跨种子波动的设计目标介绍，区分目的与实测结果。若要主张独立确认或未来泛化，冻结当前模型和校准参数，另取未接触的新数据一次性推理。现有结果不要求重切主划分或重训整套消融。

本次已将 BeatLeader 两版社区文档补入相关工作和参考文献，保留原收口记录与主实验设定。

## 附录　复核新增统计

从仓库根目录使用项目 Python 环境执行下方代码。需要保留本地 `runs/cnn_p4_sv35/` 下的 S24 四份验证清单、终点、测试预测、Sunny 和 Columnist 文件，以及 P4 数据、清洗 C 依赖、制谱者元数据、data/osu_cache 下的谱面及 Factor50 验证明细。只读取已有文件，不启动训练、不写入原结果。原始对照表与 ρ_lw 可另查 [Columnist 评测结果](../../runs/cnn_p4_sv35/columnist/evaluation.json)。

打印的 H、S、C 依次为 H60、Sunny、Columnist。ACC 和权重占比以百分数输出，账号差值区间返回比例，乘 100 转换为 pp。有放回重抽的两行依次为 A2-160 − H60 的 NLL 差和 H60 − Sunny 的 ACC 差（pp）及谱面集重抽范围。末尾两组子集统计分别给出保留原权重和重算权重时的最小值、2.5% 分位数、中位数、97.5% 分位数及最大值。

<details>
<summary>展开 Python 复核代码</summary>

```python
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from dcr import cnn_p4 as p4, cnn_p4_period_c as clean
from scripts.cnn_sv35_length import account_intervals

root = p4.RUN_DIR
base = root / "gap_order/S24"
front = base / "front_scales"
read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
val = read(front / "validation.budget.json")
assert sha(front / "validation.budget.json") == read(front / "test.json")["validation"]
checked = set()
for group in ("front_scales", "front_post", "front_query", "front_skip"):
    for key, proof in read(base / group / "validation.budget.json")["proof"].items():
        arm, seed = key.rsplit(".", 1)
        folder = (base if arm == "H60" else base / arm) / "to90" / seed
        for name in ("final.pt", "val_scores.csv"):
            assert sha(folder / name) == proof["files"][name]
        checked.add((arm, seed))
assert len(checked) == 51 and len({arm for arm, _ in checked}) == 17

ds = p4.evaluation("test")
ids, a, b, w, y = np.asarray(ds.ids), ds.ia, ds.ib, ds.weight, ds.y
def correct(d):
    return ((1 + np.sign(d[b] - d[a])) / 2 == y).astype(float)

def ensemble(arm, mode):
    frames = []
    for seed in "012":
        path = front / "test" / arm / seed
        assert sha(path / "test_scores.csv") == read(path / "meta.json")["test"]
        frame = pd.read_csv(path / "test_scores.csv").set_index("beatmap_id")
        frames.append(frame.loc[ids, ["score", "u"]].to_numpy())
    d, u = np.mean(frames, axis=0).T
    beta, eps, rho = val[mode]["params"][arm + ".ensemble"]["all"]
    assert rho == 0
    x = (d[b] - d[a]) / np.sqrt((np.exp(2*u[a]) + np.exp(2*u[b])) / 2)
    prob = eps + (1 - 2*eps) * expit(beta*x)
    return correct(d), -y*np.log(prob) - (1-y)*np.log1p(-prob)

h, loss = ensemble("H60", "full")
_, dan_loss = ensemble("H60", "dan")
_, a2 = ensemble("A2-160", "full")
sun = pd.read_csv(root / "length/reference/scores.csv").set_index("beatmap_id")
s = correct(sun.loc[ids, "Sunny"].to_numpy())
col = pd.read_csv(root / "columnist/test_scores.csv").set_index("beatmap_id")
c = correct(col.difficulty.reindex(ids).to_numpy())
labels = pd.read_csv(root / "columnist/columnist_charts.csv")
labels = labels[labels["keys"] == 4]
sets = p4.chart_table().loc[ids].beatmapset_id.to_numpy()
common = np.isin(ids, col.index)
free = common & ~np.isin(sets, labels.beatmapset_id)
mapper = pd.read_csv("data/processed/beatmap_meta_full.csv").set_index("beatmap_id").mapper_id
seen = mapper.loc[ids].isin(mapper.loc[clean.load_records("train").beatmap_id.unique()]).to_numpy()
print("common, free, seen mapper", common.sum(), free.sum(), seen.sum())

rows = ds.rows.reset_index(drop=True)
i, j = np.concatenate([g.index.to_numpy()[np.array(np.triu_indices(len(g), 1))]
                       for _, g in rows.groupby("player_id", sort=False) if len(g) >= 2], axis=1)
assert np.array_equal(ids[a], rows.beatmap_id.values[i])
assert np.array_equal(ids[b], rows.beatmap_id.values[j])
logloss = rows.loss.to_numpy(float)
passed = logloss <= np.log1p(-0.965)
line = passed[i] != passed[j]
assert line.sum() == 288509
print("NLL", np.average(loss, weights=w), np.average(dan_loss[line], weights=w[line]))
both = lambda flags: flags[a] & flags[b]
masks = {"full": w > 0, "unseen mapper": both(~seen), "dan": line,
         "common": both(common), "no ID": both(common & ~np.isin(ids, labels.beatmap_id)),
         "no set": both(free)}
for name, mask in masks.items():
    values = {"H": h[mask], "S": s[mask]}
    pairs = [("H", "S")]
    if name in ("common", "no ID", "no set"):
        values["C"] = c[mask]
        pairs += [("H", "C"), ("S", "C")]
    scores = {k: 100*np.average(v, weights=w[mask]) for k, v in values.items()}
    ci = account_intervals(ds.account[mask], w[mask], values, pairs, 2000)
    print(name, mask.sum(), 100*w[mask].sum()/w.sum(), scores, ci)

family, groups = pd.factorize(sets)
n = len(groups)
rng = np.random.default_rng(20261226)
counts = rng.multinomial(n, np.full(n, 1/n), size=2000).astype(float)
def resampled_sum(v):
    keys = family[a]*n + family[b]
    mat = np.bincount(keys, weights=v*w, minlength=n*n).reshape(n, n)
    diag = mat.diagonal().copy()
    np.fill_diagonal(mat, 0)
    return ((counts @ mat)*counts).sum(axis=1) + counts @ diag

den = resampled_sum(np.ones_like(w))
for delta in (a2-loss, 100*(h-s)):
    print(np.average(delta, weights=w), np.quantile(resampled_sum(delta)/den, [.025, .975]))

from pathlib import Path
import unicodedata
import re
print("factor")
factor = read(root / "factor50/validation.json")["full"]["groups"]["all"]["by_seed"]
for arm in "ABCD":
    for metric in ["floor", "acc"]:
        vals = [factor[k][f"{arm}.bt.{metric}"] for k in "012"]
        print(arm,metric,vals,np.std(vals,ddof=1))

def song_key(bid):
    data = (Path("data/osu_cache") / f"{bid}.osu").read_bytes()
    if hashlib.md5(data).hexdigest() != table.at[bid, "checksum"]:
        return None
    meta = data.decode("utf-8-sig").split("[Metadata]",1)[1].split("[Difficulty]",1)[0]
    def field(name):
        v = re.search(r"^"+name+r":([^\r\n]*)",meta,re.M).group(1)
        return " ".join(unicodedata.normalize("NFKC",v).casefold().split())
    key = field("Artist"), field("Title")
    return key if all(key) else None

table = p4.chart_table()
keys = {bid:song_key(bid) for bid in table.index}
assert all(k is not None for k in keys.values())

def compare(flags):
    mask = flags[a] & flags[b]
    print("coverage", flags.sum(), mask.sum(), w[mask].sum()/w.sum(),
          [np.average(field[mask],weights=w[mask]) for field in (h,s,h-s)])
    print(account_intervals(ds.account[mask],w[mask],{"H":h[mask],"S":s[mask]},[("H","S")],2000))
pool = table.index[table.split != "test"]
known = {keys[i] for i in pool}
new_song = np.array([keys[i] is not None and keys[i] not in known for i in ids])
new_mapper = ~mapper.loc[ids].isin(mapper.loc[pool]).to_numpy()
compare(new_song)
compare(new_mapper)
compare(new_mapper & new_song)

segment, ps = pd.factorize(ds.rows.player_id)
idx = pd.Index(ids).get_indexer(ds.rows.beatmap_id)
pair_seg = np.repeat(np.arange(len(ps)),np.bincount(segment)*(np.bincount(segment)-1)//2)
assert np.allclose(2/(np.bincount(segment)[pair_seg]-1),w)
rng = np.random.default_rng(20261226)
deltas = np.column_stack((100*(h-s),a2-loss))
fixed, rebuilt = [], []
for _ in range(500):
    keep = np.zeros(n,dtype=bool)
    keep[rng.choice(n,round(.8*n),replace=False)] = True
    charts = keep[family]
    count = np.bincount(segment,weights=charts[idx],minlength=len(ps))
    mask = charts[a] & charts[b]
    new_w = np.zeros_like(w)
    new_w[mask] = 2/(count[pair_seg[mask]]-1)
    assert np.isclose(new_w.sum(),count[count>=2].sum())
    for weights,out in ((w*mask,fixed),(new_w,rebuilt)):
        out.append((weights @ deltas)/weights.sum())
for sample in [fixed,rebuilt]:
    print("subsample",np.quantile(sample,[0,.025,.5,.975,1],axis=0))
```

</details>
