# 外部模型接入 full P4 的可行性审计（2026-11-28）

> 目的：按 full-p4-h4c-s1（rank-v1）口径测试 Franks 等人的 StepMania 难度模型，以及
> Yi 等人（ISMIR 2023 LBD）的 osu!mania 4K 制谱工作。先下载仓库、检查输入/输出/数据/权重，
> 再判断能否产出 P4 需要的 per-chart score。**本轮没有起 GPU 训练任务。**
>
> **2026-11-28 更新**：审计后找到 `bjfranks/Meatball`，里面带训练好的
> `regressor.onnx`。Franks **可以实现**：我们写了 osu!mania 4K -> 19 维 StepMania
> 序列的 adapter，跑完 1,362 test 图，P4 pair/record/macro = **0.69384 / 0.69387 /
> 0.69284**，lw **−0.0945**，coverage 1362/1362。模型在 osu!mania 上饱和（domain
> shift），结果≈log 2；详见 `results/unified/full_p4_s1/table.md` 的 External 节。
> 下文“没有 checkpoint”指的是论文 repo；Meatball 提供了权重。

## 0. 结论

- **Franks et al.（StepMania ordinal difficulty）**：确实是 difficulty estimator，但仓库里
  **没有预训练 checkpoint、没有 StepMania pack/难度标签**，且只解析 `.sm/.ssc` 的
  `dance-single`；不能直接对 H4c 的 1,362 张 `.osu` 出分。输出还是 1..20 的 ordinal class，
  不是连续 d。
- **Yi et al. / GOCT（ISMIR 2023 LBD）**：是 **audio -> chart 生成器**，不是 difficulty
  predictor；没有 per-chart difficulty 输出（`fine_difficulty` 是输入条件）。仓库没有音频、
  没有 checkpoint；H4c test 里有 **402/1,362（29.5%）** 张图出现在它的数据列表中
  （321 train / 38 valid / 43 test），直接用会有泄漏/transductive 问题。
- 因此**两者都不能按原样加进 P4 表**。可选的合法路径见 §3.3 / §4.4；最可行的是
  “Franks-style encoder + H4c BT 头”的重实现，但它已经不是 Franks 的原模型，必须改名。
- 已产出可复现审计：`scripts/audit_external_p4.py` -> `results/external_p4/audit.json`。

| work | 能产出 P4 的 per-chart d？ | 主要阻塞 | 建议 |
|---|---|---|---|
| Franks et al. | 原模型不能 | 无 checkpoint / 无 packs+标签 / 只支持 .sm / ordinal 1..20 / 域偏移 | 引用；或做 Franks-style B |
| Yi et al. / GOCT | 不能 | 生成器无 difficulty 输出 / 无音频+ckpt / 40GB 预处理 / 29.5% test 重叠 | 生成指标或引用，不进 P4 |

## 1. 已下载的仓库

| work | repo | commit | size | license | 角色 |
|---|---|---|---:|---|---|
| Franks et al., *Ordinal Regression for Difficulty Estimation of StepMania Levels* (arXiv 2301.09485) | [external/stepmania_difficulty](../../external/stepmania_difficulty/README.md) | `cf606b0` | 488 KB | MIT | StepMania 难度 ordinal 回归 |
| Yi, Lee, Lee, *Beat-Aligned Spectrogram-to-Sequence Generation of Rhythm-Game Charts* (ISMIR 2023 LBD) | [external/goct_ismir2023](../../external/goct_ismir2023/README.md) | `c8df09b` | 54 MB | MIT | audio -> osu!mania 4K chart 生成 |

两个仓库都只有代码/配置/数据列表，没有模型权重或原始音频；`.gitignore` 已忽略 `external/`，不会进 git。

## 2. P4 的硬性契约

| 项 | 值 |
|---|---|
| split | `data/processed/step1_h4c_s1.parquet` |
| test | 1,362 charts / 136,670 rows / **135,601 evaluated records** / 5,265 players / **3,517,875 comparisons** |
| calibration | val, 408,557 comparisons / 8,435 players；β 拟合后冻结 |
| score | 每张 H4c chart 一个 float，越高越难；缺失 NaN |
| 口径 | pair / record / macro 三列 NLL + lw/macro/Fisher Spearman + β + nll_beta1 + coverage |
| 禁止 | 用 test 标签拟合；用不同 chart 集不报 coverage；把生成任务和难度排序混为一谈 |

任何外部模型要通过 P4，必须能对**原始 H4c test chart**输出一个 per-chart d；不是对生成的新
chart 打分，也不是把 ground-truth star/meter 当预测。

## 3. Franks et al.（StepMania）

### 3.1 模型与输入/输出

- 输入：StepMania `dance-single` 的 note-level time series（`extract_features.py`），每事件
  31 维左右：BPM、beat 细分编码、note type（tap / hold head / tail / roll / mine）、4 列、
  jump/stair/candle/cross/drill/jack/step-jump 等 pattern 特征；变长序列。
- 输出：ordinal difficulty class 1..20（默认 `output_classes=20`），不是连续分数。
- 训练：StepMania packs 的 `chart.meter` 标签；repo 没有权重，也没有 packs/标签。

### 3.2 硬阻塞

1. **论文 repo 没有 checkpoint**：只有训练/评估代码。**但 `bjfranks/Meatball` 提供了训练好的
   `regressor.onnx`**；我们用这个 ONNX 做了推理，所以 Franks 原模型是可以跑的。
2. **没有数据**：`data/experiment/*_validated.txt` 只是人工验证的 pair 列表，不是 chart；
   没有 `.sm/.ssc`，没有 meter 标签。README 要求自己把 packs 放到 `data/raw/`。
3. **只支持 StepMania**：`simfile.open` + `simfile.notes.NoteData` + `chart.stepstype ==
   'dance-single'`；没有 `.osu` parser。H4c 是 osu!mania 4K 的 column chart。
4. **依赖缺失**：`simfile` / `msdparser` 未安装（`torch` 有）；临时 venv 里 `simfile` 还依赖
   `setuptools/pkg_resources`，Python 3.13 下需要单独锁版本，不能直接用主环境。
5. **输出粒度粗**：1..20 的 ordinal class → 作为 d 会有大量 ties；β 仍可拟合，但分辨率低。
6. **域偏移**：StepMania 的 dance-single（4 panel、jump/stair/roll/mine）与 osu!mania 4K
   （4 column、hold/chord、无 mine/roll/warp）不是同一特征空间；即使写 `.osu -> .sm`
   adapter，pattern 语义也是近似的。

### 3.3 可选路径

- **A（faithful，已做）**：用 Meatball 的 `regressor.onnx` + 我们的 osu!mania -> 19 维
  StepMania 序列 adapter → 1,362 test 图 -> 标量 d -> P4。已跑：pair 0.69384 ≈ log 2，
  lw −0.0945；模型在 osu!mania 上饱和，是 domain-shift 负结果。训练 packs/meter 标签
  不需要（推理只用权重），但**公平的 osu!mania 比较仍不能靠它**。
- **B（Franks-style reimplementation，推荐如果必须做外部 baseline）**：用他们的
  time-series encoder 结构，输入改成从 osu!mania 计算的同类 31 维序列，输出换成 scalar
  head，用 H4c train 的 within-player BT loss 训练（1M views，和 T_conv 同 recipe）。
  这是**新模型**，只能标 “Franks-style”，不能写 “Franks et al. (2023) 原模型”。
- **C**：不纳入 P4 表；在 related work 里引用，说明 domain/output 不兼容。

## 4. Yi et al. / GOCT（ISMIR 2023 LBD）

### 4.1 模型与输入/输出

- 输入：80×96 的 mel spectrogram（2 bar 一段）+ tokenized chart prefix +
  `fine_difficulty`（目标难度，float）。
- 输出：2-bar token 序列（autoregressive），再转成 `.osu`。**没有 difficulty 输出**；
  demo 页的 “result difficulty” 是生成后另行评估的（代码里没有模型预测 difficulty 的路径）。
- 数据集：6,771 charts / 2,004 beatmapsets；GOCT split = train 5,494 / valid 634 / test 643。

### 4.2 数据/权重/环境

- repo **没有 `ckpts/`**；README 指向 Google Drive 的 ~300 MB zip（未下载）。
- repo **没有音频**；`data/` 只有 `train/valid/test.json` 列表。H4c 侧 `data/` 里
  **0 个 mp3/ogg/wav**；要跑 GOCT 得先给 1,362 张图下载/对齐音频。
- 预处理：`osu-to-ddc` -> similarity cache -> `h5pyize_dataset.py`，README 说 ~40 GB H5、
  单步可到 ~30 h；依赖 `torch==1.13.1+cu117`、`hydra-core`、`librosa`、`h5py`、
  `soundfile`、`wandb`。
- **重叠/泄漏**：按 `beatmapset_id + version` 精确匹配，H4c test 的 1,362 张里有
  **402 张（29.5%）** 出现在 GOCT 数据中：321 在 GOCT train、38 valid、43 test；
  set 级重叠 379/1,143。逐图列表见 `results/external_p4/goct_h4c_test_overlap.csv`；
  任何 GOCT-based score 对这部分 test 图都是 transductive。

### 4.3 为什么不能直接进 P4

P4 要的是“给定原始 chart，估计它的难度 d”。GOCT 做的是“给定 audio + 目标难度，生成一张
chart”。两者任务不同：

- 把 `fine_difficulty` 当 d：那是输入/ground-truth star，不是模型预测，且是标签泄漏。
- 把生成 chart 的 star rating 当 d：那是“GOCT 生成的 chart 的难度”，不是原 chart 的难度；
  而且需要音频、checkpoint、40 GB 预处理。
- 用生成概率/似然反推难度：属于新的 analysis-by-synthesis 方法，不是论文输出；需要音频 +
  大量前向，且 29.5% test 重叠仍在。

### 4.4 可选路径

- **A（推荐）**：把 GOCT 放在**生成任务**的评测里（note F1 / timing / difficulty control），
  不放进 P4 难度排序表；在 P4 表里只引用，不报 NLL。
- **B**：只对 960 张非重叠 test 图做 analysis-by-synthesis（若真要做），成本高、是新方法，
  且要标 †/transductive 风险；不建议本轮做。
- **C**：不做。

## 5. 建议

1. **Franks 原模型已经跑通**（Meatball ONNX + adapter），但结果是 domain-shifted、pair≈log 2；
   只能作为外部参照单独进表，不能冒充 osman-trained baseline。GOCT 仍不应按原样进 P4
   （生成器，没有 per-chart difficulty 输出）。
2. 如果审稿/对比需要“外部 learned difficulty baseline”，唯一相对可行的是
   **Franks-style B**：用他们的 time-series encoder 结构 + osu!mania 特征 + H4c BT 头；
   明确写“reimplementation”，不能冒充原模型。工作量约等于再做一个 T_conv 量级的臂
   （特征 adapter + 1M 训练 + P4 评分）。
3. GOCT 作为**生成模型**引用/评测；不建议为了凑 P4 造 proxy。
4. 如果只是想要更多外部难度信号，现有表里已经有 osu! star、MinaCalc、Sunny、Daniel；
   这些是真正的 per-chart difficulty 信号，和 P4 口径兼容。

## 6. 产物

- 仓库：`external/stepmania_difficulty/`、`external/goct_ismir2023/`、`external/meatball/`（均 MIT，已被 gitignore）。
- 审计脚本：`scripts/audit_external_p4.py`。
- 审计输出：[audit.json](../../results/external_p4/audit.json)（含 GOCT 重叠、音频/权重/依赖检查）；
  [goct_h4c_test_overlap.csv](../../results/external_p4/goct_h4c_test_overlap.csv)（402 张重叠图的逐图列表）。
- Franks 适配/评分：`scripts/export_franks_meatball_scores.py`、`scripts/add_franks_scores.py`、
  `results/external_p4/franks_meatball/s1/`；P4 结果见 `results/unified/full_p4_s1/table.md`
  的 External 节。
- 本文档：`docs/plans/2026-11-28_external_p4_feasibility.md`。

## 7. 下一步（需要你拍板）

1. **默认建议**：Franks 原模型已经作为 **domain-shifted 外部参照**单独进表（pair≈log 2，
   不进 headline 排名）；GOCT 仍只作生成模型引用。
2. 如果要有意义的 osu!mania 外部 learned baseline：批准 **Franks-style B**。我会：
   - 写 osu!mania 4K -> 31 维 time series 的 adapter（4 列、hold、BPM、pattern 特征）；
   - 复用他们的 time-series Transformer 结构 + scalar head，用 H4c train 的 BT loss、1M views、
     与 T_conv 同 recipe；
   - 明确命名 `Franks-style`，不冒充原论文模型；
   - 产出 d_test/d_val，按 P4 口径进表。
3. GOCT 若要做，只能走生成指标（note F1/timing/difficulty control）或 analysis-by-synthesis
   代理；后者要音频 + 40 GB 预处理 + 大量前向，且 29.5% test 重叠，不建议本轮做。
4. 如果只是想要更多外部难度信号：现有 osu! star / MinaCalc / Sunny / Daniel 已经是
   per-chart difficulty，且与 P4 兼容；`nascent` 之类支持 `.osu` 的第三方难度库可作为补充，
   但需要单独审计。
