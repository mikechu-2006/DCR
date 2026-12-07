# DCR 课程项目海报设计定稿

**成品**　单页英文海报 [Poster.pdf](../Poster.pdf)，80 × 100 cm，纵向。完整可编辑版面见 [Poster.svg](../Poster.svg)。适用于走廊展览、3 分钟讲解和 2 分钟问答。

**主标题**　*Which Chart Is Harder?*  
**副标题**　*Learning osu!mania chart difficulty from player performance*

观众先看两张真实四键谱面并作出判断，再看同一批玩家在哪张谱上准确率较低。这组观察引出成对负对数似然（NLL），也解释了两个模型如何从成绩中学习。下方用 Full 留出结果比较四种方法，用两张真实产品卡片展示玩家会看到什么。

## 一、页面尺寸

以成品左上角为原点，横向向右、纵向向下，以下尺寸单位均为 cm。

| 纵向范围 | 高度 | 用途 |
|---|---:|---|
| 0–1 | 1 | 上留白 |
| 1–13 | 12 | 页眉 |
| 13–13.5 | 0.5 | 区间距 |
| 13.5–67.5 | 54 | 左右长谱、中栏论证与模型结构 |
| 67.5–68 | 0.5 | 区间距，可供产品输出引导线穿过 |
| 68–97 | 29 | Full 结果表、双指标点图和两张产品卡片 |
| 97–99 | 2 | 页脚 |
| 99–100 | 1 | 下留白 |

| 中心区横向范围 | 净宽 | 用途 |
|---|---:|---|
| 0–1 | 1 | 左页边 |
| 1–13 | 12 | Chart A |
| 13–14 | 1 | 引导线与栏间距 |
| 14–66 | 52 | 中栏 |
| 66–67 | 1 | 引导线与栏间距 |
| 67–79 | 12 | Chart B |
| 79–80 | 1 | 右页边 |

两侧谱面画框各 **12 × 54 cm，宽高比 2∶9**。中栏上半部占 26 cm，中间留 1 cm，下半部占 27 cm。页眉、结果和页脚均可使用 78 cm 的版心宽度。

## 二、页眉与两侧谱面

页眉显示 **AIAA 3111 COURSE PROJECT POSTER**、**Group 42**、**CHU Wenhao & WANG Xiangqian**。中间放主标题与副标题。左右谱面上方依次放官方曲绘和曲名标签。

| 标记 | 完整谱面 | Beatmap ID | 展示片段 | osu! 星级 | 全局密度（音符/秒） |
|---|---|---:|---|---:|---:|
| A | *Triumph & Regret* · Regret | 767046 | 314–317 s | 5.48 | 12.11 |
| B | *We Want To Run* · elekton’s sprint | 2327934 | 53–56 s | 5.39 | 11.88 |

两组数值放在曲名标牌靠中间的一侧。星级来自 Full 的谱面元数据快照。全局密度用完整谱面的击打物件数除以从第一个音符开始到最后一个物件结束的秒数，长按计为一个物件。 [谱面元数据](../data/processed/beatmap_meta_full.csv)

两张谱以相同列宽、时间尺度、音符样式和判定线位置渲染，产品卡片采用对应完整谱面的 1× 估值。页脚标注 osu! 曲绘来源和 atturbo555 制作的 O2Jam Music & Beat 皮肤。

谱面旁只留一条游戏提示 *Press the matching key when a note reaches the line.* 在 A 图上标一次 *hit line*，两图均使先打的音符更接近判定线。游玩动作、长按和同时按键由电脑演示。观众无需等待演示即可跟上海报。

## 三、中栏上半部：问题、观测与训练损失

### 1. 问题定义

**Which chart will the same player play more accurately?**

英文正文可用 *We compare a player’s best recorded accuracy across charts they played repeatedly. These comparisons give us evidence about relative difficulty.* 在第一次出现时写全 *accuracy (ACC)*。pair-best 支持“重复游玩后的最佳记录”这一解释。练习次数因人、因谱而异，难度在本项目中以同玩家段的相对表现来操作化。[数据口径](full_union_report.md)

### 2. A／B 的真实玩家行为

问题右侧以信号蓝大字标出 **76.8%**，紧随其下标明这是在 B 谱上准确率较低的比例。246 个共同玩家段各贡献一次比较。横带左侧标 **Lower on A · 23.2%**，右侧标 **Lower on B · 76.8%**。下方列出 **57 lower on A · 0 ties · 189 lower on B**。图注写 *Best accuracy on the full charts. The side panels show excerpts.* [观测与评测数据](poster_assets/full_results.json)

### 3. NLL 如何指导训练

小标题用 **How does one comparison train the model?** 示例用 *A player’s best accuracy is higher on chart A than on chart B.* 界定同一位玩家的观测。每种模型分别为 A、B 产生标量难度，分数越高表示越难。模型给“A 谱的最佳准确率更高”分配的概率为

$$
p_A=P(\mathrm{ACC}_A>\mathrm{ACC}_B)=\sigma(d_B-d_A).
$$

若本次观察到 A 的准确率更高，损失为 $-\ln p_A$。用三格示意同一个观察下的损失。预测概率为 **20%** 时 NLL 为 **1.61**，为 **50%** 时 NLL 为 **0.693**，为 **80%** 时 NLL 为 **0.22**。标题用 *Illustrative probabilities for this outcome*，中间格标 *Random guess*，表示给两种结果各分配 50% 的概率。

若 B 的准确率更高，本次损失为 $-\ln(1-p_A)$。平局按两方向各半计入默认训练口径。每个线性头最小化所有训练比较的平均 NLL，并使用 L2 正则。一次 A 占优的观察推动模型增大 $d_B-d_A$，其他玩家的反向观察则施加相反的更新方向。用一条标为 *Training only · pairwise NLL* 的回箭头指向下方两个线性头。 [损失定义](metrics.md) · [线性头实现](../scripts/step2_cm3p_rank.py)

## 四、中栏下半部：两条模型路径

标题用 **Two ways to read the same chart**。两条方法在 52 cm 宽的中栏中上下排列，每条都从左到右。上方放小型预训练示意，下方放发布模型的推理路径。谱面图标在两条路径中复用同一个例子。

| 方法 | 预训练小图 | 推理主线 |
|---|---|---|
| **data2vec audio-style pipeline** | *Our self-supervised pretraining.* 团队预训练谱面编码器。学生读取遮挡后的序列，在遮挡位置预测教师从完整序列得到的表征。 | 四键谱面 → 20 通道时间序列 → data2vec 编码器（拟合线性头时冻结）→ 谱面向量与 Sunny、MinaCalc 分数 → **Linear head** → 难度分 |
| **CM3P_ext linear** | *Match charts with their metadata.* 一张谱面与几组元数据并列，标出真实配对，表示预训练中的对比学习。 | 四键谱面 → 事件 tokenizer → 冻结的 CM3P 谱面编码器 → 谱面向量与 Sunny、MinaCalc 分数 → **Linear head** → 难度分 |

data2vec 预训练小图用箭头连接到编码器。推理主线用实线，玩家成绩进入线性头训练的路径用虚线。两个头各自拟合，两个估计器各自输出。 [模型图 SVG](poster_assets/model_paths.svg) · [data2vec 预训练](../data2vec_main/README.md) · [CM3P 预训练](../external/cm3p/README.md)

**贯穿上下区的引导线。** A 和 B 从谱面内侧接入 *Score each chart independently*。入口连到两种可选方法，每张完整谱面可以用任一模型单独打分。两个模型输出汇到 *Selected estimator*，经过 *Reform calibration*，再分支接到右下方的 A、B 卡片。

## 五、结果区与页脚

结果区以 **DCR leads on NLL** 标出 DCR 的优势；Spearman 的最高值在表中单独加粗。左侧约 36 cm 放 **Predicting player performance**、四行表格和双指标点图。右侧约 39 cm 并排放两张产品卡片。

| 结果资产 | 上版内容与口径 |
|---|---|
| **Full 测试表** | 行依次为 **Sunny + MinaCalc、DCR、CM3P、osu! star**。两列为 **NLL ↓** 和 **Weighted Spearman ↑**。标注五五开预测的参照 NLL 0.693。 |
| **双指标点图** | 两图共享表格行序并使用实际指标刻度。NLL 由左向右递减，Spearman 由左向右递增。一根标为 *Better performance* 的长箭头横跨两图，止于右图边界内。 |
| **产品卡片** | A、B 均来自 DCR 在 1× 下的实际界面，保留曲名、连续显示值和段位标签。A 为 **4.95 · Reform 4 high**。B 为 **11.29 · Reform 11 low/mid**。 |

结果表采用 Full P4（H4c s1）统一评测。测试集同时留出玩家和谱面，覆盖 1,362 张谱面和 3,517,875 次同玩家比较。每次比较等权计算 pair NLL，概率尺度在验证集拟合后冻结。加权 Spearman 来自同一批测试数据，纳入至少有 10 张谱面的 3,336 个玩家段。表中的 DCR、CM3P、Sunny + MinaCalc、osu! star 分别对应 `D_ext5`、`cm3p_ext`、`rules`、`star`。 [统一评测表](../results/unified/full_p4_s1/table.md)

产品界面中，普通段连续显示值按 `value - 3.0` 算。段号仍按校准锚点编号，档位取校准值的小数。校准值 14.5 显示 **11.50 · Reform 11 mid**，校准区间 **[14.0, 15.0)** 对应左侧显示值 **[11.00, 12.00)**。更新后的两张截图由浏览器加载新版显示函数取得。 [显示规则](../deploy/mma/client/core.js#L71)

页脚 2 cm 保留数据出处、曲绘来源和游戏皮肤署名。osu!mania 4K Full pair-best 从六份官方成绩 SQL dump 合并构建。海报页脚印档案网址、两种排名采样和四个随机采样日期。 [osu! 官方档案](https://data.ppy.sh/) · [Full 合并口径](data.md#35-full三集并集1k--10k--randommerge)

- 2026-09-01 排名快照。 [Top 1,000](https://data.ppy.sh/2026_09_01_performance_mania_top_1000.tar.bz2) · [Top 10,000](https://data.ppy.sh/2026_09_01_performance_mania_top_10000.tar.bz2)
- Random 10,000 快照。 [2026-07-13](https://data.ppy.sh/2026_07_13_performance_mania_random_10000.tar.bz2) · [2026-08-01](https://data.ppy.sh/2026_08_01_performance_mania_random_10000.tar.bz2) · [2026-09-01](https://data.ppy.sh/2026_09_01_performance_mania_random_10000.tar.bz2) · [2026-11-05](https://data.ppy.sh/2026_11_05_performance_mania_random_10000.tar.bz2)

## 六、视觉与交付

### 视觉理念 · 切分

大字像一记重拍。深色页眉让视线在纸面上停住，宽展的衬线字形给提问留出声音。细小的课程名与署名各守一端，靠同一条基线维持平衡。

两侧窄幅图像给纸面定下节拍。每一列都有可以追随的方向，每一次重复都允许眼睛捕捉其中的差异。精细校准的对齐让读者能够在两侧往返，沿相同尺度比较。

颜色随对象移动。石板灰蓝与信号蓝分别跟随 A、B，从曲名、观测比例一直延伸到产品图签。大号数字在留白中突出主要观测，色带的实际长度让读者也能用眼睛判断差距。模型图中，DCR 用青绿，CM3P 用琥珀橙，两色延续至评测表行底、方法名和点图。靛蓝专用于训练损失，三格概率示例按由浅到深排列。

靠近纸面时才显出的细节承载第二层阅读。小数点、表格行距、引线转折与公式下标都值得逐项推敲。模型名称与连接方向贴近各自的图形，正文和图注使用 Nimbus Sans，报头与主要百分比使用 Nimbus Roman。

完整 SVG 内嵌图像并按内容分层。标题、正文、公式、模型图、表格、点图和箭头可以在矢量编辑器里继续修改。谱面皮肤图、曲绘和产品截图保留为高分辨率位图。PDF 使用原谱面 PDF 资产，文字字体嵌入。经修改的版式应维持单页 **800 × 1000 mm**。 [版面生成脚本](poster_assets/build_poster.py) · [整页预览](poster_assets/poster_preview.png)

## 七、现场讲解

| 时间 | 指向位置 | 讲解动作 |
|---|---|---|
| 0:00–0:25 | 两侧 A／B | 解释四轨各对应一个键，邀请观众猜哪张谱更难。 |
| 0:25–0:55 | 问题与行为横带 | 揭晓共同玩家段的真实分布，说明为什么比较同一个人的最佳准确率。 |
| 0:55–1:40 | NLL 与训练虚线 | 用 20%、50% 和 80% 讲概率损失，以五五开作为参照。面对老师补充分差、相反观察和线性头更新。 |
| 1:40–2:15 | 两种模型 | 沿实线解释两种读谱方式，指出预训练任务与共同的传统输入。 |
| 2:15–3:00 | Full 结果与产品卡片 | 指出两项指标各自的结果与方向，沿输出箭头落到 A、B 的实际难度估计。 |

两分钟问答可在电脑上展示真实游玩或切换算法。同学可重看刚才猜过的谱，老师可追问 Full 切分、编码器输入或训练目标。

