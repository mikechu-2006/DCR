# 2026-12-26 文献检查

检索窗口：2026-11-26 至 2026-12-26。基准为 [refs.bib](../../report/refs.bib)（其中条目标注访问日期 2026-12-10）和 [related work](../../report/paper/sections/02_related_work.tex)。仓库中未找到更早的单独文献检查记录；本文件记录本次结果。

检索来源：arXiv API（关键词加日期过滤）、Crossref、公开网页搜索、GitHub、Hugging Face、VSRG Dan 基准。结论：**本次没有发现会推翻或改变 H60/S24/清洗 C/现有评测口径的新同行评审论文。最需要处理的是一个未被引用的 2026-11-08 模型发布，而不是新论文。**

## 1. 需要处理：Columnist（2026-11-08）

- [GitHub](https://github.com/Kominaru/columnist) · [模型卡](https://huggingface.co/Quenlla/columnist) · [数据](https://huggingface.co/datasets/Quenlla/columnist-data)
- osu!mania 4K 图表基础模型；在 62,161 张无标签 4K 谱上预训练，再用 8,453 张有标签谱微调；预训练编码器 6.3M 参数。
- 输出模式标签、相似谱、整谱难度（star-like）、最难段和逐行难度曲线。难度与官方 star rating 的 Spearman 0.94；线性校准后 MAE 0.33 star。
- 输入为音符行（按下、长条头尾）、到上一行的时间、当前 SV 倍率；不使用 snap/BPM；使用可见的 scroll-speed 变化。
- 难度标签来自 chart ordering/星级与社区标签，**不使用玩家成绩比较**；与 DCR/H60 的“同一玩家在两张谱上的成绩比较”目标不同。它把 SV 作为输入，而当前任务按 SV35 定义排除 SV。
- 最初不在当前 related work 和 refs 中；2026-12-26 已把 Columnist 补入 [related work](../../report/paper/sections/02_related_work.tex)、定位表和 [refs.bib](../../report/refs.bib)。发布日 2026-11-08 早于 refs 的访问日期 2026-12-10，因此看起来是上次检查漏掉的非论文发布。
- 影响：这是目前最接近的 osu!mania 4K 内容难度模型，审稿人可能要求引用或对比。它不是直接的玩家比较模型，所以不推翻 H60 的结果；但若保留“图表内容预训练 + 行为微调”的 DCR 叙事，它是比 CM3P 更新的 content baseline；若最终主结果是 H60（无 chart SSL），则主要作为 related work 和可能的 content-supervision baseline。
- 如果要做对比：它的难度是星级目标，不是 NLL 概率模型；应按 Sunny 一类方法处理，以 ρ_lw/ACC 为主，NLL 只在统一拟合 β/ε 后作辅助。必须先检查训练重叠：它在 2026-10 前训练了 62k 预训练谱和 8,453 张标签谱，可能包含当前 test 谱；直接比较前需排除或核对。它还把 SV 作为输入，而当前任务按 SV35 定义排除 SV。因此更建议先引用/定位，不急着放进主表。
- 建议行动（2026-12-26 已执行 related work/refs 部分）：在 related work 增加一段或一行 positioning；在 refs.bib 增加 misc 条目（Kominaru/Quenlla，2026，访问日期 2026-12-26）；在 limitations/future work 说明目标与 SV 差异。
- **后续（2026-12-26）**：已完成 P4/SV35 test 评测，见 [Columnist 评测](2026-12-26_cnn_sv35_columnist.md)。在 1,287 张共有谱上 Columnist ACC 71.411%、ρ_lw 0.5694，低于 Sunny 74.738%/0.6432 和 H60 77.292%/0.6974，高于官方 Star 65.138%/0.4134；公开标签重叠 564/1,287，排除后方向不变。它仍不是玩家行为模型，也不作为干净的外测基线。定位决定：Columnist 取代 CM3P 作为现有 DL 难度基线，CM3P 保留为冻结特征 + 行为读出的对照。

## 2. 方法学相邻：新的 BT/比较图工作

- **Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs**（arXiv:2612.03258，2026-12-02，v2 12-18）。对有固定特征的线性 BT，独立信息量是比较图的秩，不是边数；硬标签时还取决于定向；给出插值/可分离阈值。与当前“788,061 对但只有 1,292 张测试谱”的有效样本量讨论相关，也与欠约束/种子聚合问题有关。不会改变 H60 结果；若正文讨论有效样本量或逐谱 BT oracle，可引用。
- **Likelihood-Free Significant Rankability Test through Hodge Projection**（arXiv:2611.35353，2026-11-26）。不假设 response link 的 rankability 检验；可用于检查比较数据是否存在共享分数差结构。当前报告直接采用 BT 分数差模型，若审稿人质疑该假设，可作可选诊断；不是必做。
- 其他相邻但更早或影响有限：Deep Ranking with Heterogeneous Effects（2026-04，异质效应）、Regularization in Paired Comparison Models via Pseudo-Games and Phantom Players（2026-06）、LLM/item difficulty 的 paired comparison 工作（2026-10）。本次不把它们当作新发现。

## 3. 检查过但影响有限或不直接相关

- IEEE Access 2026 的 Gil 与 Kang（[DOI](https://doi.org/10.1109/ACCESS.2026.3712365)）已在 refs；不是新文献。
- 图表生成：Time-based Chart Partitioning（AIIDE 2026）、Transfer Learning for Rhythm Game Chart Generation（arXiv:2610.14955，2026-10-10）等属于生成任务，不改变难度估计结论。
- 社区模型/算法：O2Jam 7K Level Predictor（7K、label regression）、XDC1（4K Dan 算法，2026-11-27 更新，VSRG 基准上官方 RC MAE 0.180，README 自报 tuned 0.169/held-out 0.168）、其他 4K 图表分析工具；均非同行评审论文，且不是玩家成绩比较模型。XDC1 只有在更新 Dan 外部基线时才考虑，其 README 要求使用前联系作者。
- HCI：Investigating Osu!（ACM PACM HCI，2026-11-02）是 osu! 社区/输入表现的定性研究，不涉及图表难度模型。
- LLM/item difficulty 的 paired comparison 论文（AIME 2026 等）不与图表难度直接相关。
- 本次检索没有发现 2026-11-26 之后新的同行评审 osu!mania 4K/7K 难度估计论文，也没有发现会改变固定 180 天/SV35 协议的新数据基准。
