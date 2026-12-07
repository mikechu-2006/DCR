# 统一口径结果汇总（2026-11-27）

> 目的：把仓库里散落在 `docs/experiments.md`、各 `results/*/summary*`、海报与 E1/E3 报告中的
> 难度序结果，统一到**一套可复现的成对 NLL 口径**：三种加权（玩家 / 玩家谱面对 / 比较次数）、
> 在 train/val 上拟合并冻结的 sigmoid 尺度 β、逐玩家 l 加权 Spearman。本轮**没有重训任何
> GPU 模型**，只对已有导出分数和 CPU 可拟合的冻结内容线性头做重算。
>
> 产物：`results/unified/full_p4_s1/`（全量 P4）、`results/unified/full_p2_s1/`（全量 P2）、
> `results/unified/legacy/`（1k / randommerge P2/P4 5 seeds）。指标实现：`scripts/rank_metric_suite.py`。
> **实验设置与口径参数**（split、校准集、模型超参、外部特征集、复现命令、机器可读 registry）
> 见 [docs/rank_protocol.md](rank_protocol.md) 与 `results/unified/registry.json`。

---

## 0. TL;DR

| 协议 | 口径 | 最好的干净方法 | pair NLL | record NLL | macro NLL | spearman_lw |
|---|---|---|---:|---:|---:|---:|
| 全量 P4（H4c s1，1,362 test 图） | 双重冷启动 | **D 臂（a20d E1+E3，1M，无 external；pair/record 与 T_conv 并列）** | **0.56852** | **0.57213** | 0.58427 | 0.5718 |
| 全量 P4 | 双重冷启动 | **T_conv（20ch random-init a20d，1M）** | **0.56849** | **0.57221** | 0.58413 | **0.5885** |
| 全量 P4 | 双重冷启动 | T_patch（2-frame patch Transformer，1M） | 0.59002 | 0.59271 | 0.60101 | 0.5320 |
| 全量 P4（H4c s1） | 双重冷启动 | **DCR + external（msd+sunny+log_length+OD，post-hoc）** | **0.56301** | **0.56683** | **0.57705** | **0.5876** |
| 全量 P4 | 双重冷启动 | C 臂（a20d rank，1M） | 0.57233 | 0.57483 | **0.58239** | 0.5779 |
| 全量 P4 | 双重冷启动 | CM3P + external 线性 | 0.57142 | 0.57599 | 0.58605 | 0.5736 |
| 全量 P4 | 双重冷启动 | Sunny / rules | 0.60449 / 0.60469 | 0.60835 / 0.60862 | 0.61114 / 0.61142 | 0.5431 / 0.5428 |
| 全量 P2（pair-random 70/30 + 5 折 chart-disjoint） | 新图 | **CM3P + external 线性** | **0.57623** | **0.58108** | **0.59614** | **0.5656** |
| 全量 P2 | 新图 | Sunny / rules | 0.60676 / 0.60682 | 0.60869 / 0.60882 | 0.60828 / 0.60836 | 0.5436 / 0.5438 |

外部参照：**Franks（StepMania ONNX + osu!mania adapter）** pair 0.69384 ≈ log 2（0.69315），
lw Spearman −0.0945；这是 domain shift 的负结果，见 §2.2，不进 headline 排名。

四条最重要的结论：

1. **口径差异比大多数方法差异还大。** 同一个 D 臂：pair NLL 0.56852 → macro NLL 0.58427（+0.0157）。
   内容-only 时 D vs C 在 pair 上 D 好 −0.00380、在 macro 上 C 好 +0.00188（**符号翻转**）；
   但给 D 加上 external（post-hoc，msd+sunny+log_length+OD）后 **DCR+external 在三种口径下都最好**
   （0.56301 / 0.56683 / 0.57705），翻转消失。先定口径，再谈排名。
2. **固定信号必须拟合尺度 β。** 不拟合时 MSD 的 pair NLL 是 **1.1705**（比 log 2 还差，等于随机以下）；
   在 train 上拟合 β=0.146 后是 **0.6256**。star 从 0.6685 → 0.6386，Sunny 0.6085 → 0.6045。
   学习出的头自带尺度（β≈0.8–1.4），固定信号没有，所以「与 head 不同阶」不可直接比。
3. **全量 P2 与全量 P4 的绝对 NLL 不可互比**（不同玩家/图/比较集与 β 校准集）；1k、randommerge
   同样只能表内比。跨协议只能读「方法排序是否一致」。
4. **同一 1M 预算、同一 full-FT 配方、只换前端：卷积 stem 明显有用；随机初始化 a20d 已与预训练 D 打平。**
   T_conv（20ch random init，无预训练）pair 0.56849 ≈ D 0.56852、好于 C 0.57233；
   把 3 层 conv 换成 2 帧线性 patch（T_patch）后掉到 0.59002（pair +0.02153，lw 0.5885→0.5320）。
   T_patch 仍在随预算改善（300k 0.61257 → 1M 0.59002），所以这是固定 1M 的结论，
   不是“conv-free Transformer 永远追不上”；但在这个预算下，局部时序卷积的归纳偏置明显有用。
   注意 C/D 仍是 top-4 微调（D 还带 teacher 辅助头），和 T_conv 的 full FT 不同配方，
   所以“预训练无用”不能单独归因；clean 的对照是 T_conv vs T_patch。

---

## 1. 口径定义

### 1.1 三种等权 NLL

玩家段 $p$ 玩过 $l_p$ 张图，内部比较数 $C(l_p,2)$，玩家内平均损失 $\bar L_p$：

| 口径 | 公式 | 直觉 |
|---|---|---|
| **pair**（比较次数等权） | $\sum_p L_p / \sum_p C(l_p,2)$ | 随机一次比较（旧表的基本都是这个） |
| **record**（玩家谱面对等权） | $\sum_p l_p \bar L_p / \sum_p l_p$ | 随机一条 (玩家段, 谱面) 记录 |
| **macro**（玩家等权） | $\frac1P\sum_p \bar L_p$ | 随机一个玩家段 |

旧表的问题不是算错，而是**混着用且不标注**：`step2_rank_eval.py` 的 `nll_per_instance` 是 pair
（且旧表常用 strict-pair 子集），`D_record` 改用 record 但没有 macro，E1/E3 的 `s1_summary`
是 pair + 在 test 上重拟合 β。三者放在一起看会得出不同结论。

### 1.2 sigmoid 尺度常数 β

$$q_{ij}=\sigma\!\left(\beta (d_j-d_i)\right)$$

- 学习出的 head：BT 训练已把尺度吸进权重，β 接近 1；原始 d 可以直接进 sigmoid。
- 固定信号（Sunny / Daniel / MSD / star / 官方星级）：原始分差单位任意。β=1 时 sigmoid 会饱和，
  NLL 既不是信号质量也不是排序质量。**必须拟合 β 才能和 head 同阶比较。**
- 本轮协议：β 在**独立校准集**上按**同一加权口径**拟合，然后**冻结**到 test；绝不在 test 上重拟合。
  - 全量 P4：校准集 = val（55,281 行 / 408,315 比较；与 test 玩家、图都不同）。
  - 全量 P2：校准集 = train（pair-random 70%；P2 没有 val）。
  - 1k / randommerge：校准集 = train。
- 对每个方法、每个口径各拟合一个 β；`metrics.csv` 里同时给出 `nll_beta1`，即不校准时的 NLL，
  用来看「尺度校正吃掉了多少」。

### 1.3 逐玩家 Spearman

$\rho_p=\mathrm{Spearman}(d|_{S_p},-\mathrm{loss}|_{S_p})$，只取 $l_p\ge 10$。主报
**l 加权** $\sum l_p\rho_p/\sum l_p$（随机 (玩家, 谱面) 对），同时给 macro（随机玩家）与 Fisher-z。
β 是严格正的倍率，不改变 Spearman；它是排序质量的稳健性检查。

### 1.4 实现与校验

实现：`scripts/rank_metric_suite.py`（每玩家流式构对，支持 2,300 万～5,200 万比较；校准对可采样封顶）。

- **全量 P4**：用 in-sample β（calib=test）复跑四臂，pair NLL 与官方 `behavior_arm_eval.py`
  逐位一致：A +3.1e-6、C +1.1e-5、D +5.9e-6、Linear +8.3e-8（残差来自官方 strict-pair
  3,517,702 vs 本轮全量 3,517,875）。
- **1k P2/P4**：in-sample β 下，引擎 pair NLL 与 `rank_eval` 的 **all-pairs** `nll_all_per_instance`
  最大差 **6.7e-16**；与旧 `summary.csv` 的差（3e-4～6e-3）完全来自 strict-pair 子集。
- 因此新表与旧表的差异 = 口径差异，不是实现差异。

---

## 2. 全量 P4（H4c s1，双重冷启动）

**协议**：`step1_h4c_s1.parquet`（train 546,289 / val 55,281 / test 136,670 行）；test = 1,362 张
D2V-unseen 图、5,265 个可比较玩家段、**3,517,875 次比较**；β 在 val 上拟合后冻结。
1M = 1M pair-views 微调预算；300k 是同轨迹快照。D 臂 = a20d E1+E3（rank 头 + 标量教师均值辅助头）。

**external 特征集**：旧 `*_ext` 行只用 msd_overall + sunny_star（项目旧 L0 集）；本版新增的
`DCR + external` 行用扩展集 **msd_overall + sunny_star + log_length + OD**，其中
log_length = log(hit_length 秒)，OD ∈ [0,10]；另测 log_n = log(1+n_notes) 与 log_length 两个
长度代理（二者高度共线，见 `scores_ext.external.json`）。D_ext* 是 **post-hoc 线性堆叠**：
权重在 val 上按 BT NLL 拟合、冻结到 test，encoder 与 1M fine-tune 不变；β 也在 val 上拟合，
因此它是「D + 校准」而不是端到端重训臂，读数时按此理解。2026-11-28 已把 ext5（及全部
D_ext 变体）的 weights/mu/sd 内嵌进本地 D 1M checkpoint 的 external_calibration 字段
（base tensors 不变；sha 与 sidecar 见 docs/rank_protocol.md §3.4）。注意所有 external 集都默认包含
msd_overall + sunny_star；所谓「DCR + log_n + log_length + OD」即 msd+sunny+log_n+log_length+OD
（ext5，0.56195，数值最低但 log_n/log_length 共线、权重一负一正），而「log_length+OD」的
简洁推荐口径是 ext_len_od（0.56301）。若**完全去掉 msd+sunny**、external 只留
log_n+log_length+OD，则 D_len_od_only = **0.56577 / 0.56964 / 0.58155（lw 0.5782）**：
相对纯 D（0.56852）仍有 −0.0028 pair 的增益，但大部分 external 增益（约 −0.004）来自
msd+sunny，长度/OD 只贡献约 −0.003。

| 方法 | pair NLL | record NLL | macro NLL | β(pair) | spearman_lw | spearman_macro |
|---|---:|---:|---:|---:|---:|---:|
| **D 臂（a20d E1+E3，1M，无 external）** | **0.56852** | **0.57213** | 0.58427 | 1.091 | 0.5718 | 0.5612 |
| **T_conv（20ch random-init a20d，1M）** | **0.56849** | **0.57221** | 0.58413 | 1.350 | **0.5885** | **0.5801** |
| T_patch（2-frame patch Transformer，1M） | 0.59002 | 0.59271 | 0.60101 | 1.475 | 0.5320 | 0.5263 |
| **DCR + external（msd+sunny+log_length+OD，post-hoc）** | **0.56301** | **0.56683** | **0.57705** | 1.011 | **0.5876** | **0.5794** |
| D + external（msd+sunny+log_n+OD，post-hoc） | 0.56305 | 0.56675 | 0.57723 | 1.011 | 0.5877 | 0.5794 |
| DCR + log_n + log_length + OD（msd+sunny+log_n+log_length+OD，post-hoc） | **0.56195** | **0.56562** | **0.57664** | 1.017 | **0.5886** | **0.5802** |
| DCR + log_n + log_length + OD（不含 msd/sunny，post-hoc） | 0.56577 | 0.56964 | 0.58155 | 1.014 | 0.5782 | 0.5675 |
| D + external（msd+sunny，post-hoc） | 0.56470 | 0.56842 | 0.57851 | 1.010 | 0.5839 | 0.5756 |
| D_record（record 加权训练，1M） | 0.57101 | 0.57556 | 0.59281 | 1.359 | 0.5723 | 0.5567 |
| **CM3P + external 线性** | 0.57142 | 0.57599 | 0.58605 | 0.889 | 0.5736 | 0.5640 |
| CM3P + external（msd+sunny+log_n+OD，联合重拟合） | 0.57038 | 0.57493 | 0.58516 | 0.916 | 0.5760 | 0.5672 |
| C 臂（a20d rank，1M） | 0.57233 | 0.57483 | **0.58239** | 1.386 | 0.5779 | 0.5716 |
| Linear（a20d 冻结探针） | 0.58008 | 0.58586 | 0.60291 | 1.025 | 0.5407 | 0.5247 |
| A 臂（8ch E1，1M） | 0.58996 | 0.59177 | 0.60203 | 1.130 | 0.5380 | 0.5307 |
| C 臂（300k） | 0.57772 | 0.58099 | 0.58590 | 0.846 | 0.5631 | 0.5529 |
| D 臂（300k） | 0.57720 | 0.58084 | 0.58825 | 0.976 | 0.5539 | 0.5433 |
| T_conv（300k） | 0.57337 | 0.57835 | 0.58850 | 1.004 | 0.5626 | 0.5524 |
| T_patch（300k） | 0.61257 | 0.61368 | 0.61512 | 1.082 | 0.4774 | 0.4756 |
| A 臂（300k） | 0.59828 | 0.60221 | 0.60903 | 0.878 | 0.5253 | 0.5177 |
| Sunny | 0.60449 | 0.60835 | 0.61114 | 0.714 | 0.5431 | 0.5362 |
| rules（Sunny+MinaCalc 线性） | 0.60469 | 0.60862 | 0.61142 | 0.980 | 0.5428 | 0.5351 |
| rules（msd+sunny+log_n+OD） | 0.60374 | 0.60769 | 0.61146 | 0.983 | 0.5424 | 0.5354 |
| Daniel | 0.61898 | 0.62364 | 0.62853 | 0.544 | 0.4999 | 0.4868 |
| CM3P 线性 | 0.62334 | 0.62847 | 0.63698 | 0.828 | 0.4232 | 0.4074 |
| MSD overall | 0.62564 | 0.62962 | 0.63371 | **0.146** | 0.4685 | 0.4574 |
| osu! star | 0.63860 | 0.64044 | 0.64142 | 0.474 | 0.3980 | 0.3898 |
| data2vec a20d + external † | 0.54828 | 0.55307 | 0.56803 | 1.013 | 0.6104 | 0.5997 |
| data2vec a20d + external（+log_n+OD）† | 0.54847 | 0.55291 | 0.56746 | 1.023 | 0.6099 | 0.5994 |
| data2vec a20d † | 0.57341 | 0.57836 | 0.59214 | 1.040 | 0.5571 | 0.5435 |

† **transductive / mapset-leaky 上界，不是干净全量 P4 数字**：d2v 用的
`chart_content_d2v_a20d_prod` 在预训练时见过全部图（含 H4c holdout 的 song set），不能和
A/C/D/Linear/CM3P 或固定信号比，也不进 headline 排名。

**读法**：

- **内容-only 时 pair 口径下 T_conv（0.56849）与 D（0.56852）并列最好**，均好于 C（0.57233）
  与 CM3P_ext（0.57142）；但 **macro 口径下 C 臂仍最好（0.58239 vs T_conv 0.58413、D 0.58427）**。
  conv-free 的 T_patch 在三种口径下都差 T_conv 0.017–0.022（pair 0.59002、lw 0.5320 vs 0.5885）；
  T_patch 300k→1M 从 0.61257 降到 0.59002，差距在缩小但 1M 仍未追平。给 D 加 external 后，
  **DCR + external（post-hoc）到 0.56301 / 0.56683 / 0.57705（pair/record/macro）**，
  三种口径都最好，lw Spearman 也从 0.5718 提到 **0.5876**；external 对 D 的增量（−0.0055 pair、
  −0.0072 macro）大于 D 相对 C 的增量。E3 教师本身的边际收益仍对加权敏感（见 D vs C）。
- 记录加权（D_record）没有改善 record NLL（0.57556 vs D 0.57213），说明「按记录重训」不是
  记录口径指标变好的充分条件。
- 固定信号里 Sunny 0.60449 与 rules 0.60469 几乎相同，说明在这批 H4c 高难图上 MinaCalc
  对 Sunny 没有增量；MSD 经 β 校正后 0.62564，仍明显弱于 Sunny。
- **不校准 β 的代价**：MSD 1.1705 → 0.6256（β=0.146），star 0.6685 → 0.6386，Sunny 0.6085 → 0.6045。

### 2.1 标准 Transformer 对照（2026-11-28 追加）

**设计**：T_conv 与 T_patch 都从随机初始化、`--freeze none` 全训，同一 H4c s1、1M pair views、
K=4/24 窗、lr 5e-5/5e-4、batch 4×≤6、bf16、seed 0、无早停、export last。T_conv 用现有 3 层
conv 前端；T_patch 换成不重叠 2 帧 `Linear(40→512)+LayerNorm`（无 GELU/conv），token 数仍为
800 @50Hz，trunk/PE/pool/head/loss 完全不变；`model.trunk_init_seed=0` 使两臂 trunk/head
初始化相同，只差 stem。两臂都**没有预训练**，C 的 `--init d2v` 不算这一对照。

**结果**：T_conv 1M pair/record/macro = 0.56849 / 0.57221 / 0.58413（lw 0.5885，β 1.350）；
T_patch = 0.59002 / 0.59271 / 0.60101（lw 0.5320，β 1.475）。配对点估计
Δ(T_patch−T_conv) = +0.02153 / +0.02051 / +0.01688，lw −0.0565。T_conv 与 D 在 pair/record
上打平（Δ −3.7e−5 / +8.0e−5），好于 C（pair −0.00384）；macro 上 C 仍最好。

**预算趋势**：T_conv 300k→1M 0.57337→0.56849（−0.00488）；T_patch 0.61257→0.59002
（−0.02255），差距从 0.03920 缩到 0.02153。T_patch 在 1M 仍在改善，因此结论限定为
「固定 1M、单 seed」；要区分“卷积归纳偏置”与“收敛更慢”，下一步应给两臂同预算加 2M/4M。

### 2.2 外部 StepMania 模型：Franks et al. (2023)

**模型**：`external/meatball/regressor.onnx`，bjfranks/Meatball 发布的 ONNX 回归器，基于
Franks et al., *Ordinal Regression for Difficulty Estimation of StepMania Levels* (2023)；
StepMania `dance-single` 训练，输入 19 维 per-beat 序列，输出标量（越高越难）。

**适配**：osu!mania 4K `.osu` -> Meatball `data_point` 的 19 维序列（BPM/240、note-level
one-hot、progress、time/duration、delta、tap/hold/tail），hold -> HOLD_HEAD + TAIL，4 列
1:1 映射到 StepMania panel；beat 0 取第一个 uninherited timing point，按 1/48 beat snap
吸收整数 ms 时间戳；8 个 60-beat 窗口 -> ONNX。**不重训、不用 H4c 标签**；val 1,534 +
test 1,362 张（9 张 val 图不在 `data/osu_cache`，test 全覆盖）。

**结果**：pair / record / macro = **0.69384 / 0.69387 / 0.69284**，β(pair)=0.0112，
lw Spearman **−0.0945**，nll_beta1 = 1.219 / 1.217 / 1.244，coverage 1362/1362。
log 2 = 0.69315：pair/record 在 chance 附近且略差，macro 略低，Spearman 为负。

**解读**：模型在 StepMania 的 ITG/DDRX 顶端饱和（100 张抽样里 92 张落在 105–108），
因为 osu!mania 4K 的密度远高于 StepMania dance-single；β 被 val 压到 0.011，仍只到
chance。**这是 domain-shift 负结果，不是 osu!mania-trained baseline；不能和 content-only
排名混排。** 公平的 osu!mania 比较需要把 Franks-style encoder 在 H4c 上重训（新模型），
不是这个原模型。

**In-domain  sanity  check**：同一 ONNX 模型在 StepMania 测试谱 `nekonabe.sm` 上随 meter
单调：Beginner 1 → −3.82、Easy 2 → 15.43、Medium 6 → 48.16、Hard 9 → 70.12
（`scripts/test_meatball_stepmania.py`）。说明模型/19 维特征在 StepMania 域内是工作的，
osu!mania 的饱和是 domain shift，不是 adapter 坏了。

---

## 3. 全量 P2（新图，chart-disjoint）

**协议**：full pairbest 重新做 pair-random 70/30（train 1,328,533 / test 569,543 行），
图分 5 折、每折用「不含该折图」的 train 行拟合冻结内容线性头（test 行不参与拟合）；固定信号不需要
拟合。所有方法共用 18,492 张 test 图、566,630 条记录、16,823 个玩家段、**22,950,653 次比较**；
β 在 train 上拟合后冻结。**D 臂/E1 类端到端模型没有 P2 分数**（需要 GPU 重训），故 P2 表不含它们。

| 方法 | pair NLL | record NLL | macro NLL | β(pair) | spearman_lw | spearman_macro |
|---|---:|---:|---:|---:|---:|---:|
| **CM3P + external 线性** | **0.57623** | **0.58108** | **0.59614** | 1.006 | **0.5656** | **0.5496** |
| CM3P + external + log_length + OD（post-hoc） | 0.57596 | 0.58084 | 0.59599 | 1.022 | 0.5664 | 0.5505 |
| data2vec a20d + external † | 0.55815 | 0.56590 | 0.58824 | 1.023 | 0.5899 | 0.5669 |
| data2vec a20d + external（+log_length+OD，post-hoc）† | 0.55783 | 0.56560 | 0.58749 | 1.020 | 0.5911 | 0.5687 |
| data2vec a20d † | 0.57489 | 0.58497 | 0.61278 | 1.011 | 0.5414 | 0.5061 |
| Sunny | 0.60676 | 0.60869 | 0.60828 | 0.767 | 0.5436 | 0.5447 |
| rules（Sunny+MinaCalc） | 0.60682 | 0.60882 | 0.60836 | 1.023 | 0.5438 | 0.5450 |
| rules（msd+sunny+log_n+OD） | 0.60553 | 0.60776 | 0.60850 | 1.023 | 0.5426 | 0.5427 |
| CM3P 线性 | 0.61709 | 0.62414 | 0.64319 | 0.961 | 0.4378 | 0.4054 |
| Daniel | 0.62267 | 0.62582 | 0.63007 | 0.599 | 0.4903 | 0.4809 |
| MSD overall | 0.62636 | 0.62974 | 0.63381 | **0.164** | 0.4664 | 0.4570 |
| osu! star | 0.63878 | 0.64150 | 0.64427 | 0.529 | 0.4040 | 0.3985 |

† 同上，d2v 内容表是 transductive 上界；干净 P2 结论以 CM3P + external 线性为准。

**读法**：CM3P + external 线性在三种口径下都是最好的干净方法；尾部同样随口径翻转
（CM3P 线性 pair 0.61709 好于 Daniel 0.62267，macro 0.64319 差于 0.63007）。MSD 的 β=1 NLL
是 1.1947，再次说明固定信号不校准不可比。

---

## 4. 1k / randommerge P2/P4（已有 5-seed 实验的统一重算）

完整表（8 方法 × 4 协议 × 5 seeds × 3 口径）在 `results/unified/legacy/summary.md` /
`summary.csv` / `per_seed.csv`。摘要（5-seed mean，pair / record / macro NLL；β 在 train 上拟合冻结）：

| 协议 | 方法 | pair | record | macro | spearman_lw |
|---|---|---:|---:|---:|---:|
| 1k P2 | CM3P + external MLP | **0.5693** | **0.5791** | 0.5945 | 0.5447 |
| 1k P2 | CM3P + external 线性 | 0.5819 | 0.5882 | **0.5927** | 0.5435 |
| 1k P2 | CM3P 线性 | 0.6173 | 0.6236 | 0.6309 | 0.4409 |
| 1k P2 | Sunny | 0.6320 | 0.6350 | 0.6340 | — |
| 1k P4 | CM3P + external MLP | **0.5847** | 0.5885 | **0.5945** | 0.5349 |
| 1k P4 | CM3P + external 线性 | 0.5922 | **0.5957** | 0.5977 | 0.5340 |
| 1k P4 | Sunny | 0.6354 | 0.6391 | 0.6421 | 0.5050 |
| randommerge P2 | CM3P + external 线性 | **0.5838** | **0.5834** | **0.5856** | 0.5626 |
| randommerge P2 | CM3P + external MLP | 0.5889 | 0.5977 | 0.6176 | 0.5133 |
| randommerge P2 | Sunny | 0.6056 | 0.6012 | 0.5925 | 0.5381 |
| randommerge P4 | CM3P + external 线性 | **0.5818** | **0.5824** | **0.5869** | 0.5640 |
| randommerge P4 | CM3P + external MLP | 0.5873 | 0.5983 | 0.6223 | 0.5067 |
| randommerge P4 | Sunny | 0.6049 | 0.6012 | 0.5931 | 0.5405 |

**读法**：1k 上 MLP 的 pair 优势（−0.0126 / −0.0075）在 record 上缩小、在 macro 上**消失甚至反号**
（1k P2：MLP 0.5945 vs 线性 0.5927）；randommerge 上 external 线性本来就是最好（README 原有结论），
在三种口径下都成立。这与「1k 的 MLP 优势没有迁移」一致，但也说明旧表把 MLP 的优势说强了。

---

## 5. 其它有数据但未进主表

| 实验 | 状态 | 原因 |
|---|---|---|
| 1k canon / audio-on / published 子集 5-seed | 未纳入 | 与主表同一批 split，但本轮为省机时只跑到一半；信号 parquet 仍在，可补跑 `rank_metric_suite.py` |
| 海报 Full（80/20 账号留出，52,045,743 test 比较） | 未重算 | 协议是「新玩家、老图」（P3 类），不是 P2/P4；旧数字见 `poster_assets/full_results.json`（pair、1M 采样 + all-pairs） |
| VSRG Dan benchmark | 不适用 | 外部 Dan MAE，是第三个评测口径，不能和 rank-NLL 换算 |
| 10K / randommerge 全量 ISOR/Koishi | 不适用 | 只有全量/子集，没有 P2/P4 split |
| 10K P2/P4 | 缺失 | 没有生成 split 与 per-chart 信号 |
| Full-chart frozen probe（全曲滑窗，冻结 encoder） | 已完成（负结果） | [docs/full_chart_probe.md](full_chart_probe.md)：B3 比 Linear 差 +0.00346，B0 覆盖率仅 −0.00056；不继续 full-chart fine-tune |
| Track-collapse probe（24 窗当轨道，trunk 前平均） | 已完成（负结果） | 同文档 §2.5：两两平均 +0.0068，全塌缩 +0.0290；提前平均是死路 |
| H4c 300k 臂 / D_record | 已纳入 P4 表 | 同轨迹快照/同协议臂 |
| H4c 标准 Transformer 对照（T_conv/T_patch） | 已纳入 P4 表 | 20ch random-init full FT，1M；T_patch 仍在随预算改善，固定 1M/单 seed |
| H4c DCR + external（post-hoc） | 已纳入 P4 表 | 权重/β 都在 val 上拟合，标注为校准结果，不是端到端重训 |
| 1k randommerge 的 MLP / canon 窗口池化 | 部分纳入 | randommerge 7 信号已纳入；canon 池化不在本轮 |
| 全量 P2 的端到端臂（A/C/D） | 缺失 | 需要 GPU 在 P2 split 上重训，本轮按约定不做 |

---

## 6. 报告建议

1. **主表用 full P4（H4c s1）+ pair 口径**，报 **DCR + external 0.56301**（record 0.56683 /
   macro 0.57705）、D 臂 0.56852、T_conv 0.56849（与 D 并列）、C 臂 0.57233、T_patch 0.59002、
   CM3P_ext 0.57142、Sunny 0.60449；**同时给 record/macro 两列**，并注明 D+external 是在 val 上做
   post-hoc 校准（encoder 未重训），而内容-only 的 D vs C 在 pair/macro 下反号、T_conv vs C 同向
   （pair/record T_conv 好、macro C 好）——这三点要一起写清楚。外部 Franks（StepMania
   adapter）作为 domain-shifted 参照单独报：pair 0.69384 ≈ log 2、lw −0.0945，不要和 DCR
   或 content-only 行混排。
2. **full P2 报 CM3P + external 线性 0.57623**（pair/record/macro 都最好），注明端到端臂不可用、
   d2v 为 transductive †。
3. 1k / randommerge 继续报 5-seed mean±std，但**按 pair/record/macro 三列**；如果要保留旧表，
   必须标注 strict-pair 与 test-β 拟合口径，不能和新表混排。
4. 任何固定信号（Sunny/star/MSD）的 NLL 都必须带「β 在哪个集合上拟合」；不拟合 β 的 NLL 不要报。
5. 不报 captured：它的分母 ceiling 是 pair 加权拟合的，在 record/macro 口径下没有对接定义；
   h4c 的 ceiling 0.513483 也只在 P4 pair 口径下有意义。

## 7. 文件与复现

| 内容 | 位置 |
|---|---|
| 指标引擎 | `scripts/rank_metric_suite.py` |
| 全量 P4 分数/指标/表 | `results/unified/full_p4_s1/`（`table.md`、`metrics.json/csv`、`scores_meta.json`） |
| 全量 P4 分数构造 | `scripts/make_full_p4_scores.py` |
| 标准 Transformer 对照 | `scripts/add_std_patch_scores.py`、`scripts/slurm/h4c_std_patch.slurm`、`results/d2v_e1_e3/h4c/a20d/{1m,300k}/{T_conv,T_patch}/s1/` |
| Franks StepMania 外部模型 | `scripts/export_franks_meatball_scores.py`、`scripts/add_franks_scores.py`、`scripts/test_meatball_stepmania.py`、`external/meatball/regressor.onnx`、`results/external_p4/franks_meatball/s1/` |
| 全量 P2 split | `data/processed/step1_full_pairbest_p2_s1.parquet`（`scripts/step1_pairbest_resplit.py`） |
| 全量 P2 分数/指标/表 | `results/unified/full_p2_s1/`、`scripts/make_full_p2_scores.py` |
| rules 基线 | `scripts/add_rules_column.py` |
| 1k / randommerge 重算 | `results/unified/legacy/`（`summary.md`、`per_seed.csv`、`validation.csv`） |
| DCR + external / rules 臂 | `scripts/add_external_arms.py`、`scripts/add_rules_column.py` |
| 实验协议与设置 | [docs/rank_protocol.md](rank_protocol.md)（protocol rank-v1.1） |
| 机器可读实验登记 | `results/unified/registry.json` |

最小复现：

~~~bash
# 全量 P4（β 在 val 上拟合，test 冻结）
python scripts/make_full_p4_scores.py --fit-pairs 2000000 \
  --out results/unified/full_p4_s1/scores.parquet \
  --meta-out results/unified/full_p4_s1/scores_meta.json
# 追加 20ch random-init T_conv/T_patch（2026-11-28）
python scripts/add_std_patch_scores.py
# 外部 StepMania 模型（Franks et al.；需要 onnxruntime）
python scripts/export_franks_meatball_scores.py --splits val,test
python scripts/add_franks_scores.py
python scripts/rank_metric_suite.py \
  --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores.parquet \
  --out results/unified/full_p4_s1/metrics.json \
  --out-csv results/unified/full_p4_s1/metrics.csv --calib-pairs 5000000

# 全量 P2（β 在 train 上拟合，test 冻结；--common 对齐 chart 集）
python scripts/step1_pairbest_resplit.py \
  --in data/processed/step1_full_pairbest.parquet \
  --out-prefix data/processed/step1_full_pairbest_p2 --seeds 1 --force
python scripts/make_full_p2_scores.py \
  --out results/unified/full_p2_s1/scores.parquet --fit-pairs 2000000
python scripts/add_rules_column.py \
  --scores results/unified/full_p2_s1/scores.parquet \
  --split-table data/processed/step1_full_pairbest_p2_s1.parquet --fit-pairs 2000000
python scripts/rank_metric_suite.py \
  --split-table data/processed/step1_full_pairbest_p2_s1.parquet \
  --calib-split train --test-split test \
  --scores results/unified/full_p2_s1/scores.parquet \
  --out results/unified/full_p2_s1/metrics_common.json \
  --out-csv results/unified/full_p2_s1/metrics_common.csv \
  --calib-pairs 5000000 --common
~~~

**DCR + external（post-hoc 校准，2026-11-27 追加）**

~~~bash
cp results/unified/full_p4_s1/scores.parquet results/unified/full_p4_s1/scores_ext.parquet
python scripts/add_external_arms.py --mode p4 \\
  --base-scores results/unified/full_p4_s1/scores_ext.parquet \\
  --split-table data/processed/step1_h4c_s1.parquet --calib-split val --fit-pairs 2000000
python scripts/rank_metric_suite.py --split-table data/processed/step1_h4c_s1.parquet \\
  --calib-split val --test-split test \\
  --scores results/unified/full_p4_s1/scores_ext.parquet \\
  --out results/unified/full_p4_s1/metrics_ext.json \\
  --out-csv results/unified/full_p4_s1/metrics_ext.csv --calib-pairs 5000000
~~~

结果列：`D_ext2/ext3/ext4/ext5/ext_len/ext_len_od`、`cm3p_ext4`、`d2v_ext4`（†）、`rules4`；
权重与拟合 NLL 在 `scores_ext.external.json`。

## 8. 局限

- 全量 P2/P4 的指标是**点估计**，本轮没有跑逐玩家/逐图 cluster bootstrap；旧 1k/E1 表的 CI 仍然有效，
  但不能直接搬到新口径上。
- 全量 P2 的内容头为省机时用 2M/80M 的 train 比较采样拟合（每折），只影响冻结线性头权重，
  test 指标仍用全部比较；固定信号与 rules 不受此影响。
- 全量 P4 的内容头也是 2M/36.9M 采样拟合；d2v 为 transductive 上界。
- ceiling/captured 未重算；不同口径的 ceiling 需要重新定义分母，本轮不报。
- β 的 train/val 拟合仍是「同一数据集的独立 split」，不是外部校准集；对 P4 的 val 与 P2 的 train
  分别成立，但跨协议不可共享 β。
