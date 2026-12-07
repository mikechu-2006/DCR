# Rank-NLL 统一实验协议（protocol v1）

**版本**：rank-v1，2026-11-27 首版；2026-11-28 追加 DCR+external 校准臂。
**适用范围**：所有"同一玩家两张谱面谁更难"的成对 Bradley-Terry NLL 实验（全量 P4 / 全量 P2 /
1k / randommerge 的 P2/P4）。改指标定义、改校准集或改 NLL 归一化，**必须升版本号**，旧表不改口径。
**配套产物**：docs/results_unified.md（结果表）、results/unified/registry.json（机器可读登记）、
scripts/rank_metric_suite.py（指标引擎）。

---

## 1. 指标协议（normative）

### 1.1 观测单位与比较对

- 数据来自 step1/pairbest：每个 (player_id 段, beatmap_id) 恰好一行，loss = -log(1-ACC)；
  表现 perf = -loss（越高越好）。
- 同一个 player_id 段内，所有无序对 {i,j}，共 C(l_p,2) 个比较；y=1 表示 perf_i > perf_j，
  精确 tie 记 0.5/0.5。**所有 pair 都进入点估计**，不做 strict-pair 过滤（旧表做过，见 §6）。
- player_id 是 365 天窗口拆分后的段；cluster bootstrap 用 player_id_base（本轮新表只出点估计，
  不重跑区间）。
- min_l **只**用于逐玩家 Spearman（默认 10），不用于 NLL。

### 1.2 三种等权 NLL（全部要报）

记玩家 p 的内部平均损失为 mean_p，比较数 C(l_p,2)：

- **pair**（比较次数等权）：NLL = sum_p L_p / sum_p C(l_p,2)
- **record**（玩家谱面对等权）：NLL = sum_p l_p * mean_p / sum_p l_p
- **macro**（玩家等权）：NLL = (1/P) * sum_p mean_p

参考值 log 2 = 0.693147；概率 q_ij = sigmoid(beta*(d_j - d_i))，d 越高越难。
tie 按 0.5 计入；NLL 分母按上面公式，不按 pair 表行数。

### 1.3 sigmoid 尺度 beta（外部信号可比的必要条件）

- 对每个方法、每种口径各拟合一个标量 beta >= 0：
  q_ij = sigmoid(beta*(d_j - d_i))，用校准 split 上的**全部** within-player 比较（或 seed 0
  的均匀抽样，上限 5,000,000 个比较）最小化对应的加权 BT NLL；一维凸，导数二分到 1e-10。
- **beta 的坐标系是原始分数**（不是 z-score 后）；上限 1e3，触发时记 beta_at_bound。
- 校准集：**全量 P4 = val**；**全量 P2 / 1k / randommerge = train**。beta 拟合后**冻结**，
  test 上绝不重拟合、不做任何 rescale。
- 每个方法**每个口径**一个 beta（三个 beta 可不同；固定信号差异最大，见下）。
- 输出必须同时给 nll_beta1（beta=1 的同一 test NLL）作为尺度诊断。
- 学习出的 head 自带尺度（beta 常在 0.8–1.4），固定信号必须校准；例：H4c s1 上
  MSD beta=1 时 pair NLL 1.1705（> log 2，等于随机以下），beta=0.146 时 0.6256；
  star 0.6685 -> 0.6386；Sunny 0.6085 -> 0.6045。

### 1.4 逐玩家 Spearman（辅助指标）

- rho_p = Spearman(d|S_p, loss|S_p)，只取测试段中至少 10 张**有分数**图的玩家。
- 主报 l 加权：sum_p l_p rho_p / sum_p l_p（随机 (玩家, 谱面) 对）；
  另报 macro = mean_p rho_p，以及 Fisher-z（权重 l-3）。
- beta 是正倍率，不改变 Spearman；同一方法三个口径的 Spearman 应完全相同（可作为 bug 检查）。

### 1.5 覆盖与共同图集

- 每个方法在 test 上实际可评分的 chart 集不同（内容表覆盖 99.46% 等），所以：
  headline 表用 **common chart set**（所有参与方法都能评分的图），并同时报告每方法的
  n_scored_test_charts / n_test_records / n_test_players / n_test_comparisons。
- 全量 P4：test 1,362/1,362 图全覆盖，common 与全量 pair 集相同。
- 全量 P2：score universe 20,827 图；common test = 18,492 图 / 566,630 记录 /
  16,823 玩家段 / 22,950,653 比较。

### 1.6 不报 captured

captured 的分母 ceiling 是按 pair 加权拟合的，record/macro 口径下没有对应定义；本轮统一表
只报三种 NLL + Spearman。若未来要报 captured，必须先按同一加权口径重新定义/拟合 ceiling，
并作为新协议版本。

---

## 2. 数据与 split 协议

所有 split 都在 data/processed 下；除特别说明外，模型/头只在 train 上拟合，val 只用于校准，
test 只在最后评测。绝对 NLL **不能跨协议比较**（不同玩家/图/比较集与校准集）。

| 协议 ID | split 表 | 行数（train/val/test） | 评测规模 | 校准集 | beta 校准比较数 |
|---|---|---|---:|---|---:|
| full-p4-h4c-s1 | step1_h4c_s1.parquet | 546,289 / 55,281 / 136,670 | 1,362 图 / 135,601 记录 / 5,265 段 / 3,517,875 比较 | val | 408,557（8,435 段） |
| full-p2-s1 | step1_full_pairbest_p2_s1.parquet | 1,328,533 / — / 569,543 | 18,492 图（20,827 universe）/ 566,630 记录 / 16,823 段 / 22,950,653 比较 | train | 3,151,229（5M cap，21,751 段） |
| 1k-p2-s1..s5 | step1_1k_pairbest_p2_s{1..5}.parquet | ~76.8k / — / ~32.9k | 4,625 图 / 32,889 记录 / 908 段 / 1,124,179 比较（seed1） | train | 1,019 段 |
| 1k-p4-s1..s5 | step1_1k_pairbest_p4_s{1..5}.parquet | 6x6 / 4x4 / dropped | 2,116 图 / 17,915 记录 / 378 段 / 791,078 比较（seed1） | train | 617 段 |
| randommerge-p2-s1..s5 | step1_randommerge_p2_s{1..5}.parquet | 70/30 重采样 | 17,093 图 / 134,018 记录 / 8,073 段 / 3,615,390 比较 | train | 12,088 段 |
| randommerge-p4-s1..s5 | step1_randommerge_p4_s{1..5}.parquet | 6x6 / 4x4 / dropped | 7,274 图 / 72,928 记录 / 3,561 段 / 2,205,007 比较 | train | 7,103 段 |

表中 1k / randommerge 行的具体数字是 **seed1** 的规模；5 个 seed 的 test 集与比较数略有差异，
mean±std 与逐 seed 数字见 results/unified/legacy/summary.md 和 per_seed.csv。

补充：

- **full-p4-h4c-s1** 由 scripts/step1_holdout_split.py（--player-frac 0.6 --bins 5
  --val-chart-frac 0.1）生成 H4 母表，再由 scripts/make_h4c_splits.py 做 mapset-clean 过滤：
  固定 1,365 张 holdout 图（1,146 个 mapset）做 test，从 D2V 预训练池 16,487 张里剔除
  3,720 张后剩 **12,767** 张；QA 要求 train/val/test 的 chart、player、mapset 两两不相交
  （val 玩家 ⊂ train 玩家），且 test 行与母表一致。
- **full-p2-s1** 由 scripts/step1_pairbest_resplit.py --in step1_full_pairbest.parquet
  --seeds 1 生成（pair-random 70/30，实际 train frac 0.6999）。
- 1k P2 用 step1_pairbest_resplit.py（seeds 1–5）；1k P4 用 scripts/step1_p4_split.py
  （玩家 60/40 × 图 60/40、各 5 个分位层；off-diagonal 行只用于 ceiling，不参与训练）。
- randommerge 的 P2/P4 与 1k 同协议，但数据是 4 个 random 快照在 step0 合并后的 453,406 对。
- 旧 1k/randommerge 表用 strict-pair（ceiling 覆盖子集）+ test 内 beta 拟合；新表用全部
  test 比较 + train 校准 beta。两者绝对数不同，不能混排（校验见 §6）。

---

## 3. 方法设置（本轮参与汇总的全部臂）

### 3.1 H4c 端到端臂（full P4；1M = 1M pair-views 微调预算）

- **预训练**：a20d 配置 audio_style_a20.yaml，100 Hz、16 s 窗，20 通道 = 8 base piano roll +
  4 release + 5 tempo/beat/bar + 2 SV + 1 kiai；从零 20 epoch、batch 16、seed 0，训练集为
  H4c-clean 的 12,767 张图。A 臂用 8ch audio_style_base.yaml 的预训练（同一 12,767 图池）。
- **行为微调**（scripts/step2_chart_encoder.py，脚本 scripts/slurm/h4c_behavior.slurm）：
  - 1,000,000 pair views；16 s / 100 Hz，训练每图 4 个随机窗，评测至多前 24 窗；
  - batch = 4 玩家 × 每玩家至多 6 图；lr encoder 5e-5 / head 5e-4；
  - freeze topk + unfreeze 4 个 Transformer block（A/C/D）；bf16；model seed 0；
  - patience 0、export last、无早停；300k 处保存同轨迹快照 views_300000.pt；
  - A = 8ch 预训练 + rank 头；C = a20d + rank 头；D = a20d + rank 头 + 标量教师均值辅助头
    （--task teacher --aux mean --teacher-dim 1 --teacher-weight 1.0，推理只用主干 + rank 头）。
  - 教师目标：mf_dot（dim 8）在 train block 内拟合，取 64 名参考玩家的预测均值，
    按 train 图标准化为 teacher_mean_z；教师拟合的 held-out NLL 0.5902（bias 0.6154）。
  - D_record：D 的同一配置 + --rank-weighting record（每玩家损失权重 ∝ n_p / mean_n_p）。
  - 实际 D 1M：1,000,035 pair views、19,801 steps、13,575 train charts。
- **Linear 臂**：a20d 冻结全窗内容向量 + train-only 线性 probe（step2_cm3p_rank.py linear，
  λ=1e-3，无 extra signals，无 val-frac），与 C/D 的 4 窗/MLP 头不是同一聚合方式。
- 导出：results/d2v_e1_e3/h4c/a20d/1m/{C,D,D_record,Linear}/s1/ 与 .../300k/...；
  A 在 results/d2v_e1_e3/runs/h4c/shared/{1m,300k}/A/s1/。评分用 --task rank --score-only
  --max-windows 24 --repeat-eval 2（两次评分最大差 0）。
- **标准 Transformer 对照（2026-11-28 追加，T_conv / T_patch）**：两臂都从随机初始化、
  `--freeze none` 全训，同一 H4c s1、1M pair views、K=4 训练窗 / ≤24 评测窗、lr encoder 5e-5 /
  head 5e-4、batch 4 玩家 × ≤6 图、bf16、model seed 0、patience 0、export last；
  `model.trunk_init_seed=0` 使两臂 trunk/head 初始化相同，只差 stem。T_conv 用现有 3 层 conv
  前端；T_patch 用不重叠 2 帧 `Linear(40→512)+LayerNorm`（无 GELU/conv），token 数同为 800 @50Hz，
  trunk / 正弦 PE / 汇聚 / 头 / BT loss 完全不变。两臂都**没有预训练**（C 的 `--init d2v` 不是
  这一对照）。导出 results/d2v_e1_e3/h4c/a20d/{1m,300k}/{T_conv,T_patch}/s1/。

### 3.2 冻结内容线性头（CM3P / data2vec）

- 内容表：
  - CM3P：data/processed/chart_content_cm3p_local.parquet，512 维，checksum_ok 过滤后 20,827 图；
  - data2vec：data/processed/chart_content_d2v_a20d_prod.parquet，512 维，20,832 图。
    **注意：该编码器预训练时见过全部图，对 H4c/P2 test 是 transductive（表里标 †），
    不能和干净臂比。**
- 头：d = w·x；x = z(content)（线性）或 [z(content), z(msd_overall), z(sunny_star)]
  （*_ext）；z-score 的均值/方差只在 **train charts** 上算；目标函数是聚合 pair 计数的
  精确 BT NLL + L2 λ=1e-3；L-BFGS。
- P4 拟合：train 546,170（CM3P）/546,176（D2V）行、13,574/13,575 图、36.9M comparisons；
  用 seed 0 的均匀比较抽样 **2,000,000（5.42%）** 拟合（全量拟合约 9 min/head）。
- P2 拟合（chart-disjoint）：把图按 train 行负载贪心分成 5 折；对第 k 折只用「图不在第 k 折」
  的 **train 行**拟合，再给第 k 折所有图打分；每折抽样 2,000,000 comparisons；test 行不参与
  任何拟合/标准化；8 个 score 列（cm3p_linear/ext、d2v_linear/ext + 4 个固定信号）拼成
  results/unified/full_p2_s1/scores.parquet。
- 扩展 external 联合重拟合（P4 追加）：cm3p_ext4 / d2v_ext4 用
  [content, msd, sunny, log_n, OD] 重新拟合（同样的 train-only、2M 抽样、λ=1e-3）。

### 3.3 固定信号与 rules

- 来源：data/processed/rank_signals_1k.parquet（21,949 行；full 覆盖 20,832 图）：
  sunny_star（osummania_map_analyser）、daniel_star、msd_overall（MinaCalc 505）、
  od（0–10）、n_notes；data/processed/beatmap_meta_full.csv：star（osu! 官方星级，20,945 全覆盖）、
  hit_length（秒）、count_total。所有信号约定 **越高越难**。
- rules = 只用 [msd_overall, sunny_star] 的线性头（poster 的 "Sunny + MinaCalc" 基线）；
  rules4 = [msd, sunny, log_n, OD]；都在 train 上按 BT NLL + L2 1e-3 拟合（P2 抽样 2M）。
- 固定信号无训练；它们的 beta 由引擎在 §1.3 的校准集上拟合。

### 3.4 Post-hoc external 校准臂（DCR + external）

- 形式：d = w_D * z(D) + sum_k w_k * z(x_k)，在 **val** 上按 BT NLL + L2 1e-3 拟合后冻结；
  D encoder 与 1M fine-tune 完全不变。引擎随后在 val 上再拟合一个 test 用的 beta
  （所以 val 被用两次，属"校准结果"而非端到端重训，引用时要标注）。
- 特征集（H4c s1 实测；z-score 在 val 图上算）：
  - ext2 = msd + sunny（旧 L0）
  - ext3 = ext2 + log_n，log_n = log(1 + n_notes)
  - ext4 = ext3 + OD（项目旧 L3）
  - ext_len = ext2 + log_length，log_length = log(hit_length 秒)
  - ext_len_od = ext2 + log_length + OD（推荐口径）
  - ext5 = ext4 + log_length；len_od_only = log_n + log_length + OD（不含 msd/sunny）
- 拟合比较数 408,315，拟合 chart 数 1,534；权重与拟合 NLL 存在
  results/unified/full_p4_s1/scores_ext.external.json。
- P2 无端到端 D 臂；P2 上的 external 扩展用 post-hoc stack（base score + log_n/OD 或
  log_len/OD，train 2M 抽样）与 rules4，标为 post-hoc，不是联合重拟合的内容头。

**Checkpoint 内嵌校准（2026-11-28）**：本地 D 1M checkpoint
runs/d2v_e1_e3/h4c/a20d/train/D/s1/last.pt 已写入
external_calibration（ext5）与 external_calibration_variants（全部 7 个 D_ext 变体，含
weights/mu/sd/fit_nll/metrics）；model/head/sig_head 张量逐位未变。
base sha256 = 78218131df0a2d603945b0c52a4d8d521d7222658ec2931e7b44d25155c0e65b，
新 sha256 = a21245dacacf9c6b546e808f8a38a730c16bb8c274d256e845b01f14edd5711c；
sidecar 为 last.pt.external.json，checkpoint_manifest.json 同时记录 base/new sha。
推理契约：特征顺序 [D, msd_overall, sunny_star, log_n, od, log_length]，先用内嵌 mu/sd
做 z-score，再点乘权重得到 d_total；报表里的 beta 只是 NLL 归一化参数，不参与模型打分。
注入脚本：scripts/attach_external_calibration.py（可对任意 checkpoint 重复执行）。
校准 JSON 来源：results/unified/full_p4_s1/last_pt_external_calibration.json。

### 3.5 方法清单（表里的名字 -> 设置 -> 文件）

| 表中的名字 | 类型 | 训练/拟合 | 推理输入 | 干净? | 文件 |
|---|---|---|---|---|---|
| Sunny / Daniel / MSD / star | 固定信号 | 无 | 单一外部分数 | 干净 | rank_signals_1k / beatmap_meta_full |
| rules / rules4 | 固定信号线性组合 | train BT（L2 1e-3） | msd+sunny(+log_n+OD) | 干净 | results/unified/full_p4_s1/scores*.parquet |
| CM3P 线性 / CM3P+external | 冻结内容线性 | train BT（L2 1e-3，2M 抽样） | CM3P 512d (+msd+sunny) | 干净 | 同上 |
| CM3P_ext4 | 冻结内容线性 | 同上，+log_n+OD | CM3P 512d + 4 外部 | 干净 | 同上 |
| data2vec 线性 / +external / +ext4 | 冻结内容线性 | 同上 | D2V 512d (+外部) | **† transductive** | 同上 |
| A / C / D / D_record（1M, 300k） | 端到端行为微调 | 1M pair views（见 §3.1） | 仅 20ch 谱面内容 | 干净 | results/d2v_e1_e3/.../d_{val,test}.parquet |
| T_conv / T_patch（1M, 300k） | 端到端行为微调，random init，full FT | 1M pair views（见 §3.1；T_patch 只换 stem） | 仅 20ch 谱面内容 | 干净 | results/d2v_e1_e3/h4c/a20d/{1m,300k}/{T_conv,T_patch}/s1/ |
| Franks（StepMania adapter） | 外部难度模型（ONNX inference，format adapter，不重训） | 无 | osu!mania 4K 谱面 -> 19 维 StepMania 序列 | 干净但 domain-shifted | results/external_p4/franks_meatball/s1/ |
| Linear | 冻结内容线性 probe | train BT（λ=1e-3） | a20d 全窗内容 | 干净 | 同上 |
| DCR + external（D_ext*） | post-hoc 校准 | val BT（L2 1e-3）叠在 D 上 | D + 外部特征 | 干净但 post-hoc | scores_ext.parquet |
| CM3P+external（P2 ext 变体） | post-hoc / 联合 | train（见 §3.2/3.4） | 内容 + 外部 | 干净 | results/unified/full_p2_s1/scores_ext.parquet |

注意命名歧义：**DCR 是项目名**，不是某一个模型。full P4 的 "D 臂" 指 a20d E1+E3 行为微调臂；
"DCR + external" 指在该 D 臂上做 post-hoc external 校准。海报 Full 表里的 "DCR" 行则是
data2vec 内容线性（另一协议），不要混。

### 3.6 1k / randommerge legacy 重算的方法与信号

- 方法：cm3p_linear、cm3p_linear_extra（msd+sunny）、cm3p_mlp_extra、cm3p_mlp_h64_L2、
  sunny_star、daniel_star、star、msd_overall；randommerge 还从 signals_all.parquet 取全 7 信号。
- split：1k 用 step1_1k_pairbest_p{2,4}_s{1..5}.parquet；randommerge 用
  step1_randommerge_p{2,4}_s{1..5}.parquet。
- 校准：train；引擎 --calib-pairs 5000000 --seed 0；5 seed 逐 seed 跑再取 mean±std（ddof=1）。
- 产物：results/unified/legacy/{summary.md,summary.csv,per_seed.csv,validation.csv}。

### 3.7 外部 StepMania 模型：Franks et al. (2023)，2026-11-28 追加

- **模型**：`external/meatball/regressor.onnx`，bjfranks/Meatball 发布的 ONNX 回归器，基于
  Franks et al., *Ordinal Regression for Difficulty Estimation of StepMania Levels* (2023)。
  StepMania `dance-single` 训练，输出标量（越高越难），原始输出约 1..20 的 ordinal scale。
- **适配（我们写的，不是原模型的一部分）**：osu!mania 4K `.osu` -> 19 维 per-beat 序列，
  严格按 Meatball `data_point` 的布局（BPM/240、note-level one-hot、progress、
  time/duration、delta、tap/hold/tail）；hold -> HOLD_HEAD + TAIL；4 列 1:1 映射到
  StepMania panel；beat 0 取第一个 uninherited timing point，按 1/48 beat snap 吸收整数
  ms 时间戳；8 个 60-beat 窗口 -> ONNX。**不重训、不用 H4c 标签**。
- **覆盖**：val 1,534 / test 1,362（9 张 val 图不在 `data/osu_cache`，test 全覆盖）。
- **结果**（P4，β 在 val 拟合后冻结）：pair / record / macro = **0.69384 / 0.69387 /
  0.69284**，β(pair)=0.0112，lw Spearman **−0.0945**，nll_beta1 = 1.219 / 1.217 / 1.244。
  log 2 = 0.69315：pair/record 在 chance 附近且略差，macro 略低，per-player Spearman 为负。
- **边界**：StepMania 模型在 osu!mania 4K 上饱和（ITG/DDRX 顶端；100 张抽样里 92 张落在
  105–108），这是 **domain-shift 负结果**，不是 osu!mania-trained baseline；不能与
  content-only / 端到端 osu!mania 臂混排。公平比较需要把 Franks-style encoder 在 H4c 上
  重训（新模型），不是这个原模型。
- **In-domain sanity check**：同一 ONNX 模型在 StepMania 测试谱 `nekonabe.sm` 上随 meter
  单调（1 -> -3.82、2 -> 15.43、6 -> 48.16、9 -> 70.12；`scripts/test_meatball_stepmania.py`），
  说明模型/特征域内正常，osu!mania 饱和是 domain shift。
- **文件**：`scripts/export_franks_meatball_scores.py`、`scripts/add_franks_scores.py`、
  `results/external_p4/franks_meatball/s1/`。

---

## 4. 引擎与文件契约

命令行（默认值即协议默认值）：

~~~bash
python scripts/rank_metric_suite.py \
  --split-table <step1 split parquet> \
  --calib-split val|train --test-split test \
  --scores <per-chart score parquet> \
  --out <metrics.json> --out-csv <metrics.csv> \
  [--min-l 10] [--calib-pairs 5000000] [--seed 0] [--common]
~~~

默认：min-l=10，calib-pairs=5,000,000（按比较均匀抽样、按玩家设计权重），seed=0，
beta1 诊断开启，common 关闭。beta 只在 calib split 上拟合，test 只读。

**scores parquet 契约**：beatmap_id 唯一；每个方法一列 float；值越高越难；缺失用 NaN；
方法覆盖可以不同，但 headline 用 --common。

**metrics.json**：meta（split_table/scores/calib_split/test_split/min_l/calib_pairs/
calib_players/test_rows/test_ties/test_pairs_all/common_charts/seed）+
methods[method][pair|record|macro] = {nll, beta, beta_at_bound, spearman_lw,
spearman_macro, spearman_fisher_l3, n_players_spearman, nll_beta1} +
methods[method].coverage = {n_test_charts, n_scored_test_charts, n_test_records,
n_test_players, n_test_comparisons}。

**metrics.csv**：method, convention, nll, beta, beta_at_bound, spearman_lw,
spearman_macro, spearman_fisher_l3, n_players_spearman, nll_beta1, n_comparisons,
n_test_charts, n_test_records, n_test_players。

**目录约定**：
- results/unified/full_p4_s1/：scores.parquet、scores_ext.parquet、metrics*.json/csv、
  scores_meta.json、scores_ext.external.json、table.md；
- results/unified/full_p2_s1/：同上，另有 metrics_common.*；
- results/unified/legacy/：summary.*、per_seed.csv、runs/<protocol>/s<seed>/metrics.*；
- results/unified/registry.json：本文件对应的机器可读登记。

---

## 5. 新增一个方法/实验的 checklist

1. **选协议 ID**：full-p4-h4c-s1 / full-p2-s1 / 1k-p{2,4} / randommerge-p{2,4}；不要新造
   split 后仍沿用旧 ID。要新 split 就登记新协议。
2. **产出 per-chart score parquet**：beatmap_id 唯一 + 每方法一列；只在 train 上拟合；
   给 test 每张图打分；写清用了哪些特征/外部信号。
3. **不许用 test 标签拟合**：内容头只在 train 行；P2 用 5 折 chart-disjoint；任何
   calibration/early-stopping/hyperparameter 选择只用 train/val。
4. **跑引擎**：用 §4 的命令与默认参数；P4 用 --calib-split val，其余用 train；需要共同图集时
   加 --common。
5. **校验**：先用 --calib-split test（in-sample beta）复现已知方法的官方数字（见 §6）；
   若不对，先查 chart 对齐/符号/覆盖，不要直接汇报。
6. **报告**：pair/record/macro 三列 + lw/macro Spearman + beta + nll_beta1 + 覆盖
   （charts/records/players/comparisons）；注明校准集与是否 post-hoc。
7. **登记**：更新 results/unified/registry.json、对应 results/unified/*/table.md、
   docs/results_unified.md；transductive 方法加 †，post-hoc 方法注明"权重在 val 拟合"。
8. **不跨协议比绝对 NLL**：只比同一 ID 表内的排序和同 seed 的配对差。

---

## 6. 校验与已知陷阱

**必做校验**（本轮已做）：

- full P4 四臂 in-sample beta（--calib-split test）复现官方 behavior_arm_eval：
  A +3.1e-6、C +1.1e-5、D +5.9e-6、Linear +8.3e-8（残差来自官方 strict-pair 3,517,702 vs
  本轮全量 3,517,875）。
- 1k P2/P4：in-sample beta 下引擎 pair NLL 与 rank_eval 的 all-pairs nll_all_per_instance
  最大差 6.7e-16；与旧 summary.csv 的 3e-4~6e-3 差完全来自 strict-pair 子集。

**已知陷阱**：

1. 旧 summary.csv 是 strict-pair + test 内 beta，绝对值天然比新表低；不要混排。
2. 固定信号不拟合 beta 会与 head "不同阶"：MSD beta=1 时 NLL 1.17，star 0.6685 vs 0.6386。
3. 每个口径的 beta 不同；用 pair 的 beta 去算 macro 表是错的。
4. data2vec prod 内容表是 transductive（预训练见过 test 图），只能当上界（†）。
5. D_ext* 的 stack 权重与 beta 都在 val 上拟合（H4c 无独立校准块），有轻度乐观；
   对比时与 content-only 臂分开写。
6. 内容头拟合用 2M 比较抽样（P4 5.4%、P2 每折 2M/80M）；对线性头影响很小，但要记录。
7. 覆盖不同时，未加 --common 的 NLL 不可直接比；P4 恰好全员 1362/1362。
8. 不要报 captured/ceiling（除非按同口径重定义）；不要报跨协议的绝对 NLL。
9. tie 必须 0.5；直接丢 tie 或全算负例会引入偏差。
10. min_l 只影响 Spearman；不要用它过滤 NLL 的对。

---

## 7. 版本与变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| rank-v1 | 2026-11-27 | 首版：三口径 NLL、train/val 冻结 beta、lw Spearman、全量 P4/P2 与 1k/randommerge 重算 |
| rank-v1.1 | 2026-11-28 | 追加 DCR + external post-hoc 校准臂（ext2/ext3/ext4/ext5/ext_len/ext_len_od/len_od_only）与 P2 external 变体；追加 T_conv/T_patch 随机初始化标准 Transformer 对照（1M，20ch，只换 stem）；追加 Franks StepMania adapter 外部参照（P4 pair 0.69384，domain-shifted）；指标定义不变 |

**升版本规则**：改 NLL 归一化、改校准集划分、改 beta 拟合方式、把 captured 纳入主表、
改变 tie/min_l 语义 —— 都需要新协议版本并重跑全部主表；只加新方法/新臂不升指标版本，
但在 §3 登记设置。

---

## 8. 文件索引

| 内容 | 位置 |
|---|---|
| 指标引擎 | scripts/rank_metric_suite.py |
| 全量 P4 分数构造 | scripts/make_full_p4_scores.py |
| 标准 Transformer 对照 | scripts/add_std_patch_scores.py、scripts/slurm/h4c_std_patch.slurm、results/d2v_e1_e3/h4c/a20d/{1m,300k}/{T_conv,T_patch}/s1/ |
| Franks StepMania 外部参照 | scripts/export_franks_meatball_scores.py、scripts/add_franks_scores.py、scripts/test_meatball_stepmania.py、external/meatball/regressor.onnx、results/external_p4/franks_meatball/s1/ |
| 全量 P2 split / 分数 | scripts/step1_pairbest_resplit.py、scripts/make_full_p2_scores.py |
| external / rules 臂 | scripts/add_external_arms.py、scripts/add_rules_column.py |
| checkpoint 校准注入 | scripts/attach_external_calibration.py、runs/d2v_e1_e3/h4c/a20d/train/D/s1/last.pt.external.json |
| 全量 P4 结果 | results/unified/full_p4_s1/（table.md、metrics*.json/csv） |
| 全量 P2 结果 | results/unified/full_p2_s1/（table.md、metrics_common.json/csv） |
| 1k / randommerge 重算 | results/unified/legacy/（summary.md、per_seed.csv） |
| 结果总文档 | docs/results_unified.md |
| 机器可读登记 | results/unified/registry.json |
| 指标定义 | docs/metrics.md §2.1、§5、§6、§6.1 |
