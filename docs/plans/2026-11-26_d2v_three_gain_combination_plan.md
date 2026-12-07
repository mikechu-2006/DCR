# D2V 三条增益的组合方案（H4c 统一协议）

> 2026-11-26 · 状态：**方案草案（未执行，待确认）**
> 目标：把三条已在 D2V 上单独验证过的改进组合成一个方法，并在**同一干净协议**上给出
> “各自贡献 + 组合增益”的可配对数字：
> (1) 行为 pair finetune（E1）· (2) 参考玩家 mean-teacher 蒸馏（E3-B1）· (3) 结构化属性输入通道（a19d/a20d）。
>
> 证据来源：[E1](../e1_behavior_supervised_encoder.md) / [E1 clean](../e1_fix_clean_results.md)、
> [E3](../e3_signature_results.md)、[attr](../d2v_attr_results.md)、[benchmark attr](../benchmark_attr_ablation.md)；
> 计划：[行为监督计划](./2026-11-24_behavior_supervision_plan.md)、[E2/E3 计划](./2026-11-24_e2_e3_plan.md)、
> [属性通道计划](./2026-11-24_d2v_structured_inputs_plan.md)。

---

## 0. 结论先行

推荐方案：**属性通道 backbone（a19d 或 a20d）→ 行为 pair rank finetune（解冻 top-4）
→ 同时加 mean-teacher 蒸馏（E3-B1）**，在新造的 **H4c 协议**（H4 + 对 H4 test 做 mapset-clean，
pretrain 池与 finetune train 行都不含 H4 test 歌曲的兄弟谱面）上做分层配对实验。

- **为什么必须新造协议**：现有 a19d/a20d ckpt 由 D 协议（16,487 图 mapset-disjoint 池）训练，
  其中 **1,030/1,365 张 H4 test 图被预训练见过**（335 张在 D eval 池、1,030 张在 D 预训练池；只有 335 张 H4-clean），所以不能直接搬到 E1/E3 的 H4 上；
  而 set-P4（attr 原生协议）的 finetune train 块只有 162,524 行 / 3,010 图，E1 的 finetune 增益
  （−0.0044）低于该口径的 MDE≈0.005，功效不够。
- **H4c 的代价很小**：只需**重训 3 个 backbone**（a0d/a19d/a20d，各约 30 min A800，约 1.5 GPU-h；
  再加 3 次抽取约 1.5 GPU-h）。之后全部是 E1/E3 已有的 trainer 与评测。
- **组合本身几乎不需要新方法**：`step2_chart_encoder.py --task teacher --aux mean` 已经就是
  “rank + mean-teacher”；缺的只是让同一 trainer 吃 19/20 通道输入（ChartCache + loader 改造）。
- **组合实验同时是部分复核**：三条增益目前都是**单 split seed**，attr 还缺 shuffle 负对照、
  5/10 seeds 与 a19d 的 VSRG benchmark（后者正在跑）。H4c 上的 5-seed 配对实验会回答
  “增益在玩家侧划分上是否稳定”“是否可加”“a19d 还是 a20d”。
- **⚠ H4c 不是 E1/E3 的复现**：E1/E3 自己的 8ch backbone 是 chart-clean 但 **mapset-leaky**
  （holdout 预训练池 20,584 含 3,573 张 H4-test 同 set 兄弟图；1,115/1,365 张 test 图与池共享 set），
  且 finetune 用 846k 行；H4c 两者都 mapset-clean（pretrain 12,767、finetune 546k 行）。
  与 E1/E3 的历史数字只能作**外部参照**；若要桥接，加 **a0d_Hpool 桥接臂**（8ch，holdout 池
  20,584−3,573=17,011 图，~37 min GPU + 1 个 H4ch finetune）。
- **两个最大不确定项已在本地实测排除**：(a) H4c split 可本地重建（3.1 的数字）；
  (b) H4c s1 的 teacher QA **通过且更强**：held-out rank-NLL bias 0.615402 vs mf_dot 0.590157
  （**Δ−0.02525**，E3 原 H4 是 −0.0201），签名覆盖 13,651/13,651 train 图，拟合仅 ~35 s（本地 CPU）。

---

## 1. 项目结构确认（我理解的口径）

### 1.1 观测单位与两条评价轴

- 观测单位：(玩家段, 谱面) 一行，标签 `loss = -log(1-ACC)`；同一玩家两张图的 ACC 比较产生
  **成对难度序**（strict-pair BT NLL）。官方指标唯一实现是
  [`scripts/step2_rank_eval.py`](../../scripts/step2_rank_eval.py)：`--split test --ceiling-fit all --strict-pairs`，
  ceiling 是 2 折 player-cluster cross-fitted per-chart BT，captured 只在同 ceiling 内可比。
- 数据集：1k/10k/randommerge/full，以及外部 VSRG Dan benchmark（1,382 图）。
- 两条线用的 split：
  - **H4**（行为线）：1,365 张 D2V-unseen holdout 图固定为 test；玩家 60/40；train = train players ×
    non-holdout charts，val 为 train 内 10% chart-disjoint。test **3.52M** strict pairs，ceiling 0.51348。
  - **D/set-P4**（属性线）：25% beatmapset（1,716 set）留出 → pretrain 16,487 图；probe 侧
    set-P4（按 set 整组 60/40 + 玩家 60/40）；cached 版 5,204 图 / 1,925 test 图 / 1.15M comparisons，
    ceiling≈0.52448。两套绝对 NLL **不可互比**，只比同 split 的配对 Δ。

### 1.2 D2V route B 模型与三种用法

- 输入 100 Hz × 8 通道 piano roll → conv（stride 2）→ 50 Hz/512d → 12L/512d Transformer；
  span-mask + EMA teacher 自监督（[`data2vec_main/`](../../data2vec_main/README.md)）。
- 图向量：窗口内有效帧均值 → 跨窗口按有效帧数加权 → L2。三种下游用法：
  1. **冻结内容表**：`extract.py` 512d → linear/linear_extra/MLP 内容探针（`step2_cm3p_rank.py` /
     `run_p2_p4_multiseed.py`）。
  2. **行为端到端 finetune（E1）**：[`scripts/step2_chart_encoder.py`](../../scripts/step2_chart_encoder.py)
     Siamese 编码两张图 → d 头 → 同玩家 BT loss；解冻 top-4 Transformer block（conv 与底部 8 层冻结）。
  3. **加辅助头**：同 trainer 里 `--task teacher` = rank loss + `SigHead(z)` 对教师目标的 MSE；
     E3-B1 的目标是 mf_dot 教师在 train 图上预测的 64 名参考玩家平均难度 `teacher_mean_z`（1 维）。
- 三条增益刚好分别落在：(3) 输入层/预训练；(1)(2) 训练目标层。组合是“换 backbone + 换输入 +
  加一项 loss”，三者不冲突。

### 1.3 三条增益的现状（数字与证据强度）

| 增益 | 代码入口 | 已验证结果（单 seed） | 证据强度 / 未闭合 |
|---|---|---|---|
| **(1) finetune** | `step2_chart_encoder.py --task rank`，解冻 top-4 | H4 s1、1M pair views：unfrozen **0.571056** vs frozen same-head 0.595329（**Δ−0.0243**）vs 冻结内容线性 0.575467（**Δ−0.00441**；chart CI 跨 0） | 1 seed；对冻结内容表的增益较小；backbone chart-clean/**mapset-leaky**（§0 警告），H4c 不能当复现 |
| **(2) E3 mean teacher** | `--task teacher --aux mean --teacher-weight 1.0` | H4 s1、300k views：rank 0.587878 → **mean 0.574661（Δ−0.0132，两个 CI 排除 0）**；full(64d) 0.581759 更差；shuffled 0.591629 | 1 seed；E3 用 patience=5（预算伪影风险，未做 fixed-budget 复跑）；backbone 同 E1，mapset-leaky |
| **(3) attr 通道** | `data2vec_main` 的 `data.channels`；从零 20 epoch | D 协议 set-P4 s1：a0d 0.60023/0.59242 → a19d 0.58350/0.57018 → **a20d 0.57558/0.56327**（linear/+ext；a20d vs a0d **−0.0246/−0.0292**）；VSRG Dan：a0d 0.4947 → a17d 0.4472 → a20d 0.4396 | 1 seed；**shuffle 负对照未跑**；5/10 seeds 未跑；a19d 的 VSRG 在跑；a19d/a20d 主次未定 |

补充事实：
- a20d 的 ACC 增益约 2/3 来自 SV、1/3 来自 kiai；kiai 同时抬高 mapper 指纹（C3: a20d 0.1532 vs
  a19d 0.1191/a0d 0.1340），而 VSRG Dan 上 SV/kiai 的边际贡献不显著（tempo/beat/bar 为主）。
- E3 的 `--aux shuffled`（64 维）与 `mean` 共享同一 `rng`，shuffled 臂的 window 序列与主臂不同
  （已知小坑）；组合实验的 placebo 建议改成“直接置换 teacher_mean_z 的签名表”，更干净。

### 1.4 运行环境现状（决定执行顺序）

- **旧 HPC 账号 `aiaa4051_083`**：`AssocGrpSubmitJobsLimit` 卡死（最近证据 01:28），且旧 home 不可读 →
  旧账号上的 `runs/main_holdout`（8ch D2V）、`runs/attr_d/{a0d,a20d}`、E1/E3 的 `runs/behavior`、
  H4 split 表等**都视为不可用**。
- **新账号 `aiaa3111_l01_066`**：可提交（a19d benchmark 14131092/14131093 正在跑），已有
  osu_cache、a17d/a19d/a21d 的 ckpt；是**唯一可用的执行账号**。
- 本地：8 核 / 11 GB RAM / 12 GB 盘、**无 GPU**。可做 split、teacher 签名、冻结内容探针、C3/C4、
  评测聚合；GPU 训练/抽取必须 HPC。本地已确认能重建 H4 split（见 3.1 的实测数字）。
- 本地 `data2vec_main/runs/product/a20_full/checkpoints/last.pt` 是**全图 21,949 图、transductive 的
  产品 a20d**（step 27,420），不能用于 H4c 评测（预训练见过 test 图）。

---

## 2. 组合可行性分析

### 2.1 技术组合点：一个主干、两处挂载（无冲突）

```text
                 ┌──────────────── 预训练阶段（attr）────────────────┐
 .osu ──► base 8ch piano roll ──► concat release/tempo/SV/kiai ──► 12L D2V (self-supervised)
                                                           │  ckpt: last.pt (+cfg)
                                                           ▼
                 ┌──────────────── 行为训练阶段（E1 + E3）─────────────┐
 x_m, x_n ──► Eθ（解冻 top-4, conv 冻结）──► pool+L2 ──► z
                                            ├──► d = hφ(z) ──► BT(rank) L_rank
                                            └──► SigHead(z) ──► MSE(teacher_mean_z)  L_aux
                              L = L_rank + λ · L_aux      （λ=1.0；E3-B1 的设置）
```

- 组合 = `--config audio_style_a19|a20.yaml` + `--ckpt runs/h4c/<arm>/last.pt` +
  `--task teacher --aux mean --teacher-signature ...`。E1+E3 的组合**已经存在**（E3 就是这么做的），
  现在只是把 8ch 换成 19/20ch。
- 需要的代码改动集中在一处：`step2_chart_encoder.py` 现在只造 8ch 窗口、只按 8ch YAML 建模型；
  需要让它从 ckpt 的 `cfg` 恢复 `ChannelSpec`、用 `build_attribute_window` 拼窗口，
  并对 ckpt 做 `infer_in_channels` 检查（`d2v_main/checkpoint.py` 已有 helper）。
  参考实现是 `d2v_main/data.py` 的 `ChartWindowDataset`（L86-90）与 `extract.py`（L48-74）。

### 2.2 真正的障碍：现有两套协议不能直接拼接

| 问题 | 事实 | 影响 |
|---|---|---|
| H4 对现有 attr ckpt 不干净 | a19d/a20d 的 D 预训练池含 **1,030/1,365** 张 H4 test 图（335 张在 D eval 池）；只有 335 张 H4-clean | 直接拿现有 a19d/a20d 在 H4 上 finetune 会高估 attr |
| set-P4 的 train 块太小 | 162,524 行 / 3,010 图 / 10,650 players（本地 H4 表 846,065 行 / 17,620 图；E1 文档记 16,701） | E1 finetune 增益可能检测不到（set-P4 MDE≈0.005，E1 对内容表增益 0.0044） |
| 两套都只有 1 个 split seed | E1/E3 只有 H4 s1；attr 只有 set-P4 s1 | 组合结论必须自带多 seed |
| **E1/E3 自身也不完全干净** | 8ch holdout 池 20,584 含 3,573 张 H4-test 同 set 兄弟图；1,115/1,365 test 图与池共享 set | 历史数字是 chart-clean/mapset-leaky 口径；H4c 是新口径，需桥接臂而非“复现” |
| 旧账号不可读 | 旧的 8ch main_holdout、a0d/a20d D ckpt 都在旧账号 | 8ch anchor 与 a0d 控制臂也需要重训 |

### 2.3 结论：主协议用 H4c，attr 原协议留作 Track B

选择 H4c 的理由：(a) 与 E1/E3 同协议、3.5M test pairs 功效最高、teacher 签名脚本现成；
(b) mapset-clean 与 attr 线“决定性协议”的防泄漏原则一致，不退回 chart-level 泄漏；
(c) 只需重训 3 个 30 min 的 backbone，新账号自包含，不依赖旧账号；
(d) 同一套实验顺带产出 a19d vs a20d 在“finetune+teacher 组合体制下”的比较，服务主次决策。

set-P4 不废弃：它的 5-seed 补齐、shuffle 负对照、a19d benchmark 都在 Track B 并行做；
另外可用现有 a19d ckpt 做一个 set-P4 的快速 pilot（见 5.3）作为技术烟测与早期信号。

---

## 3. 推荐方案：H4c 统一协议

### 3.1 H4c 协议定义（H4 + mapset-clean）

H4 的 test 图是 1,365 张 holdout 图，但 H4 的 train 行与预训练池都可能包含**同一首歌的兄弟谱面**。
H4c 把它补干净：

1. **预训练池**：`mapset_holdout/pretrain_ids.txt`（16,487）− 与 H4 test 图同 beatmapset 的 3,720 张
   = **12,767 张**。落盘 `data2vec_main/splits/h4c/pretrain_ids.txt` + summary。
2. **finetune/val 行**：`step1_holdout_split.py`（seeds 1..5）生成的 H4 表上，
   把“与 H4 test 同 set 的 3,513 张非 test 图（按 step1 表计；其中 3,459 落在 train/val，其余只在 dropped 行）”
   改为 `dropped`（test 行保持不动）→
   **s1 实测：train 546,289 行 / 13,651 图；val 55,379 行 / 1,546 图；test 136,670 行 / 1,362 图**。
3. **QA 断言**（脚本内置）：
   - test charts = holdout ids（1,365 中 1,358–1,363 有 pair，s1 为 1,362）；train∩test charts/players/mapsets = 0；
   - val 与 train chart-disjoint；**但不要断言 val players ⊆ train players**：剔除兄弟图后，
     s1 有 95 个玩家只剩 val 行（98 行，0.18%），s2–5 为 90–122 行（0.16–0.19%）→ 生成脚本
     **删掉这些 val-only-player 行**并记录在 summary（val 只用于报告/可选早停，主协议 `--patience 0`）；
   - pretrain pool ∩ H4 test mapsets = 0；pool 12,767；
   - teacher 签名覆盖全部 H4c train charts（实测 13,651–13,835/seed）。
   注：`--ceiling-fit all` 的 ceiling 是 transductive；teacher QA 是 pair-holdout 而非 cold-player
   （沿用 E3 的 caveat），报告里必须带上。
4. 本地实测与注意：用本地 `step1_full_pairbest.parquet` 重建 H4 s1 得到 train **846,065** / val **89,912** / test **136,670** 行，与 E1 文档记录的 845,952 / 89,895 / 136,670 差 ~0.01%（行顺序/环境差异）；**新协议一律用本地重建表**，不追求与旧 HPC 表逐位相同（旧表在旧账号也不可读）。
5. 生成命令（本地 CPU，约 1-2 min/seed）：

```bash
# 1) H4 原始表
python3 scripts/step1_holdout_split.py --in data/processed/step1_full_pairbest.parquet \
  --holdout-ids data2vec_main/splits/holdout/eval_ids.txt \
  --out-prefix data/processed/step1_h4c_base --seeds 1,2,3,4,5 \
  --player-frac 0.6 --bins 5 --val-chart-frac 0.1
# 2) 兄弟谱面 → dropped；预训练池过滤（新脚本 scripts/make_h4c_splits.py）
python3 scripts/make_h4c_splits.py --meta data/processed/beatmap_meta_full.csv \
  --holdout-ids data2vec_main/splits/holdout/eval_ids.txt \
  --pretrain-ids data2vec_main/splits/mapset_holdout/pretrain_ids.txt \
  --in-prefix data/processed/step1_h4c_base --out-prefix data/processed/step1_h4c --seeds 1,2,3,4,5
```

**灵敏度协议 H4ch**（只在需要时跑）：预训练只剔除 1,030 张 H4 test 图（池 15,457），
finetune 用 E1 原样的 846k 行（chart-clean、mapset-leaky）。用途：若 H4c 下 teacher QA 不过、
或 attr 冻结增益比 D 协议明显缩水，用 H4ch 判断“是池子变小/变干净，还是方法不成立”。

### 3.2 组合方法定义

- backbone：H4c 重训的 `a0d`（8ch 控制）、`a19d`、`a20d`（从零 20 epoch；
  config 用 `audio_style_base/a19/a20.yaml`，ids=h4c pretrain）。
- 行为训练：E1 clean 协议（固定 1M pair views、`--patience 0 --export-checkpoint last`、模型 seed 0），
  `--freeze topk --unfreeze-blocks 4`；lr：主设置 encoder 5e-5 / head 5e-4（E1 clean）；
  pilot 加一组 1e-4/1e-3（E3 设置）的灵敏度。
- 教师项：`--task teacher --aux mean --teacher-weight 1.0 --teacher-dim 1`；
  teacher 签名 = `step2_teacher_signature.py --fit --train-table <h4c split s_k>`（mf_dot dim8，
  20% pair 留出 QA），输出 `teacher_mean_z`；**每个 split seed 一套签名**，另做一份“图间置换
  teacher_mean_z”的 placebo 表。
- 目标函数（**P0 版**）：`L = mean_bt(σ(d_j−d_i), y) + 1.0 · MSE(SigHead(z), teacher_mean_z)`。
  **方法级结合以附录 B 为准**：E3 不再作为并列的第二 head 回归 64 维签名，而是改造成
  **配对级教师软标签**（同一 d、同一 pair 目标内融合），区分 player 条件目标 / panel 目标 / 置信度。
- 评测：`step2_rank_eval.py --split test --ceiling-fit all --strict-pairs`（H4 原生 flags；
  与 E1/E3 相同），配对 CI 用 `rank_paired_delta.py`（player + chart cluster bootstrap 2000），
  多臂一致性由 `behavior_arm_eval.py` 的 n_maps/n_strict/ceiling 断言保证。

### 3.3 实验矩阵（每个 split seed）

| 臂 | backbone | 训练 | 作用 | pilot(s1) | 多 seed |
|---|---|---|---|---|---|
| **G0** | a0d_H4c | 冻结内容表 + 线性探针（CPU） | 8ch 内容基线 | ✓（需抽取） | ✓（CPU 便宜，逐 seed 配对） |
| **G1/G2** | a19d/a20d_H4c | 冻结内容表 + 线性探针（CPU） | attr 冻结增益（H4c 新口径） | ✓ | ✓（CPU 便宜，逐 seed 配对） |
| **F0/Fwin** | a0d / 赢家 | **冻结 same-head**（`--freeze all`，只训 d 头） | finetune 的同头对照（E1 H1a 口径） | ✓（s1） | 仅 s1 + 赢家 |
| **A** | a0d_H4c | rank finetune | E1 anchor（finetune 增益） | ✓ | ✓ |
| **B19/B20** | a19d/a20d_H4c | rank finetune | attr 在 finetune 体制下的增益 | ✓ | ✓（或只赢家） |
| **C19/C20** | a19d/a20d_H4c | rank + mean teacher | **组合主臂** | ✓ | ✓ |
| **T** | a0d_H4c | rank + mean teacher | E3 anchor（teacher 增益） | ✓ | ✓ |
| **P** | 赢家 backbone | rank + shuffled-mean teacher | placebo | ✓ | 可选 |
| **A_bridge**（条件） | a0d_Hpool（8ch；holdout 池 17,011 = 20,584−3,573） | rank finetune（H4ch，846k 行） | 与 E1 历史 0.571056 的桥接：pretrain 池变小 + clean 的代价 | 仅当需要对齐 E1 数字 | — |

组合增益的分解（同 seed、同 pair 集）：
`Δ_attr = G1/G2 − G0`；**`Δ_finetune = B − F_win`（同头冻结，E1 H1a 口径）**，`B − G_win` 只作为
“表示 vs 头/聚合”的差来报告；`Δ_teacher = C − B`；`Δ_combined = C − G0`；可加性 ≈ `Δ_combined vs 三项之和`。
pilot 优先级：**C−B（teacher 是否在 attr 上还加）> C−A（组合是否超过 E1 anchor）> B−F_win（attr 在
finetune 体制下是否加）> P−B（placebo）**。

### 3.4 训练预算与超参

| 项 | 值 |
|---|---|
| pretrain | 20 epoch，batch 16，workers 6，lr 1e-4；12,767 图 ≈ 15,940 step（797 step/epoch × 20）≈ 28-32 min/arm（A800，含属性解析开销） |
| finetune | **pilot 全臂先用 300k**（~1–1.5 h/arm）做门控；过 G1 后 A/B/C 再跑 1M（~2.5–4 h/arm）；batch 4 players × 6 charts；K=4 windows |
| 评测 | 全部窗口（max-windows 24，覆盖 99.36% 帧）；d_test 写为评测输入 |
| 每臂产物 | `runs/combined/h4c/<arm>/s<k>/`：config.json、train_log.jsonl、last.pt、d_test.parquet、metrics.json |
| 评测产物 | `results/combined/h4c/s<k>/eval_*.json`、`paired_*.json`；汇总 `results/combined/h4c/summary.md` |

### 3.5 统计与判定（预注册）

- 主指标：strict-pair rank-NLL；同一 split seed 内所有臂共享同一 pair 集与 ceiling（脚本强制）。
- 不确定性：paired Δ 的 player-cluster 与 chart-cluster bootstrap 95% CI（2000 次）。
- **估计量（先写清楚）**：5 个 split seeds 只重复 **玩家侧划分 + val 图**；test 图固定为 H4 holdout、
  backbone 的 pretrain seed 固定。所以 5 seeds 支持“玩家侧稳健性”，**不支持**“pretrain seed / 新歌集
  泛化”的强声明。若需要后者，另加 2 个 pretrain seed（每个 ~30 min，仅赢家臂 + 对应 finetune，
  约 +5–8 GPU-h）。
- 多 seed：per-seed Δ、mean±sd、符号计数；**MDE 用实测 across-seed sd 计算**（MDE=1.24×sd），
  不再引用单 seed CI 宽度。5/5 单侧 p=0.031，只能写“方向一致”；强确认需 8–10 seeds。
- 判定门：
  - **G0（数据/QA）**：H4c split QA（val-only-player 行已剔除；charts/players/mapsets 无泄漏；
    pretrain pool 0 mapset overlap）；teacher QA 每 seed **Δ ≤ −0.010** 且签名覆盖全部 train 图
    （s1–5 实测 −0.0228…−0.0253，全过）；记录两条 caveat：teacher 是 pair-holdout、ceiling 是
    `--ceiling-fit all` 的 transductive 口径。
  - **G1（pilot，s1，300k 全臂门控）**：C−B ≤ −0.005 且两个 CI 排除 0；C−A ≤ −0.005；
    B−F_win ≤ 0（attr 在 finetune 体制下不更差）；**placebo 单侧** P−B ≥ −0.002
    （打乱 teacher 不得更好；E3 的 shuffled 曾 +0.0038 更差，所以不能用双侧 |P−B|）；G1/G2 < G0。
    过门后再对 A/B/C 跑 1M 复核，复核只用于确认幅度，不重新选择 backbone。
  - **G2（多 seed，300k）**：C−B 与 C−A 的 mean ≤ −0.005、≥4/5 为负、per-seed 配对 CI 多数排除 0；
    placebo 单侧无效。达不到写“方向一致/不可检测”。
  - **G3（外部，非主门）**：把组合 ckpt 当内容表（512d）走 benchmark_attr 同协议
    （randommerge 453,406 对 linear_extra fit-all + 1,382 图推理 + 5 折 chart-group isotonic OOF），
    只报相对 a20d 0.4396 / D2V_L 0.4527 的差，不作小效应依据。
  - **负对照**：shuffled-mean teacher；attr 的 shuffle 负对照若 Track B 已补则引用，否则明确写限制。
- 报告分层：overall / LN / 长条覆盖 / 难度带；Pearson/Spearman(d,b)；窗口覆盖；
  配对 CI 用 player-cluster 与 chart-cluster 两套。

### 3.6 a19d vs a20d 的主次判定（预注册）

**backbone 选择不建立在 H4c 的 test NLL 上**（避免 selection-on-test）。只用非 H4c 证据：
(i) Track B 的 set-P4 5-seed ACC 结果；(ii) VSRG Dan MAE（a19d 在跑）；(iii) C3 mapper 指纹
（a19d 0.1191 < a0d 0.1340 < a20d 0.1532；但 C3 test 只有 470 图、1–3pt 差接近 1–2σ，只作 tie-break）；
(iv) shuffle 负对照。

规则：若 a19d 的 set-P4 5-seed 结果与 a20d 差 ≤0.005 且 Dan MAE 差 ≤0.01 → **选 a19d**（指纹更低、
kiai 是可疑风格代理）；否则选 a20d。H4c pilot 里两套 backbone 都跑（C19/C20），**若 H4c 上二者差
>0.01 且方向与 Track B 冲突，报告两套结果，不临时换主**。

### 3.7 失败模式与解读（先写清楚）

| 观察 | 解读 |
|---|---|
| C ≈ B（teacher 在 attr 上不加） | attr 通道已吸收 mean-teacher 的图表级难度信息 → **不可加**；组合仍可按 C vs A 报告 |
| C < A 但 G1/G2 ≈ G0（H4c 下 attr 冻结效应消失） | 12,767 池把 attr 效应削弱；启 H4ch 灵敏度，区分“池子变小/更干净”与“attr 无迁移” |
| B < A 明显（attr 在 finetune 体制下增益更大） | attr 与行为监督互补，组合价值更高 |
| P 显著好于 B | teacher placebo 设计有问题（检查置换/RNG），该臂作废 |
| 全部 Δ 很小 | 组合增益被更强的 backbone 稀释；回到单 seed/预算上限报告“不可检测” |

---

## 4. 改动清单（文件级）

### 4.1 代码

| 文件 | 改动 | 验收 |
|---|---|---|
| `scripts/step2_chart_encoder.py` | ① `load_encoder`：优先读 `ckpt["cfg"]`，`infer_in_channels` 校验/自洽；`load_model_state_expanded`；`score_main` 同步 ② `ChartCache` 增加 `ChannelSpec`：缓存 `ChartAttrs`、`build_attribute_window` 拼到 8ch 后；两处构造点（训练 + `_eval_frame`） ③ `save_ckpt` 写入 `cfg`（供 score/extract/诊断复用）④ metrics/config 记录 channels/groups | 合成 a20 ckpt / `runs/smoke_attr`（本地 20ch smoke）直接跑 3 step；8ch 旧 ckpt 回归不变 |
| `scripts/make_h4c_splits.py`（新） | 生成 H4c：pretrain ids、s1-5 split 表、summary+QA；含 H4ch 变体开关 | QA 全过；s1 数字与本文 3.1 一致（±少量） |
| `scripts/make_teacher_signatures.sh`（新） | 对 s1-5 跑 `step2_teacher_signature.py --fit`（实测 **~35 s/seed**，本地 CPU）；生成置换 `teacher_mean_z` placebo 表；写 QA JSON | 每个 seed 的 QA gate；s1 已实测 Δ−0.02525（强于 E3 的 −0.020） |
| `scripts/slurm/h4c_pretrain.slurm`（新） | array 0-2：a0d/a19d/a20d，20 epoch，新账号 | 3 个 ckpt + masked loss/通道健康日志 |
| `scripts/slurm/h4c_extract.slurm`（新） | array 0-2：21,949 图抽取（ckpt cfg 自动带通道） | 3 张内容表，覆盖 21,949 |
| `scripts/slurm/combined_h4c_train.slurm`（新） | array over (arm, seed)：G/A/B19/B20/C19/C20/T/F/P；300k 臂 ≈1–1.5 h、1M 臂 ≈2.5–4 h（12 h 分区，留 resume） | 每臂 d_test + metrics |
| `scripts/slurm/h4c_bridge.slurm`（条件新） | a0d_Hpool 预训练（holdout 池 17,011 = 20,584 − 3,573）+ H4ch finetune 桥接臂 | 量化“池变小 + clean”的代价，对齐 E1 0.571056 |
| `scripts/aggregate_combined.py`（新） | 复用 `behavior_arm_eval.py` 的单 seed 评测；汇总 mean±sd/sign/MDE/paired CI | summary.md/json |
| `docs/d2v_combined_results.md` | 结果与限制 | — |

注意的坑（来自审计）：
- `--patience 0` 固定预算，`--export-checkpoint last`（避免 E3 的预算伪影）；
- 8ch→19/20ch 的 zero-init 扩容只用于“没有属性预训练 ckpt”的备用臂，且 `--freeze topk` 冻结 conv1，
  新通道学不到东西 → 备用臂必须 `--freeze none` 或加 conv-unfreeze；
- shuffled placebo 不要用 `--aux shuffled`（会消耗同一 rng 改变 window 序列），改用置换签名表；
- 若某臂 val 缺失，trainer 会用 train 行采样 val（泄漏）→ H4c 表必须自带 val。

### 4.2 数据/产物（本地可先备）

- `data/processed/step1_h4c_s{1..5}.parquet` + `_summary.json`
- `data2vec_main/splits/h4c/pretrain_ids.txt`（12,767）+ summary（可选 H4ch 15,457）
- `results/behavior/e3/teacher_h4c_s{1..5}/signature.parquet` + `sig_shufmean.parquet` + JSON
- 手工 shuffle 负对照的 a20shuf 预训练（Track B，可选）
- HPC staging：`data/osu_cache`（新账号已有）、`step1_full_pairbest.parquet`(31MB)、meta csv、
  holdout ids、h4c split 表、teacher 签名、`rank_signals_1k.parquet`、`data2vec_main/` 代码；
  预训练前在 job 内建 `cache/chart_index_100.json`（登录节点建约 17 min，易受 I/O 影响）。
- **checkpoint 保留策略**：finetune 的 `last.pt` 含 optimizer，约 0.9–1.0 GB/run；~40 个 run 会超过
  HPC home 配额（旧账号 home 只有 3.8 GB）。约定：评测后只保留 `d_test.parquet`/`metrics.json`/
  `config.json`，run 的 ckpt 立刻删除；只把 **赢家臂/桥接臂** 的 ckpt 转存 scratch；训练脚本加
  `--no-save-optimizer`（或训练结束自动剥离 opt 字段）。

### 4.3 测试与验收

- 新测试：`scripts/test_chart_encoder_channels.py`
  (a) 8ch zero-expand 与同权重 8ch 前向等价；(b) 20ch 窗口 shape/组切片正确；
  (c) `teacher_mean_z` 目标覆盖/缺失 mask 正确；(d) 置换 placebo 的 target 相关≈0；
  (e) `--task rank` 在 19/20ch ckpt 上 3 step 不报错，8ch 旧路径回归。
- smoke：本地 CPU 用 `runs/smoke_attr`（20ch，2 step）+ **`runs/smoke_attr/config.yaml`**（20ch 小模型，不是 8ch 的 `audio_style_smoke.yaml`）跑通全链路。
- 端到端烟测：新账号先跑 1 个 30 step `benchmark-views` GPU job 验证 env/数据 staging，再提交 array。

---

## 5. 执行顺序与预算

### 5.1 阶段（Track A 主实验）

| Stage | 内容 | 依赖 | GPU-h | CPU/本地 |
|---|---|---|---|---|
| T0 | H4c splits + QA；teacher 签名 s1-5 + placebo + QA；代码/测试/sbatch；staging | — | 0 | ~1-2 天 |
| T1 | H4c 重训 a0d/a19d/a20d（array）+ 抽取 3 张内容表 | T0 | ~3 | — |
| T2 | 冻结内容探针 G0/G1/G2（H4c）+ 同头冻结 F0/Fwin（纯头训练） | T1 | ~1-2 | ~1-2 h |
| T3 | **pilot s1（门控）**：全臂 300k（~7–10 GPU-h）；过 G1 后 A/B/C 跑 1M（~8–12 GPU-h） | T1 | ~17–22 | — |
| T4 | 多 seed（5 seeds）筛选：A/B_win/C_win/T，300k views（4 臂 × 4 额外 seed） | T3 过 G1 | ~12–16 | — |
| T5 | 必要时 1M 复核 + VSRG 外部评测 + 报告 | T4 | ~10-30 + 1 | ~1 天 |

### 5.2 预算分层

| Tier | 内容 | 约 GPU-h | 能回答什么 |
|---|---|---|---|
| **Minimal** | T0+T1+T2+ s1 的 A/B_win/C_win/T（300k） | ~10–12 | 组合方向是否成立（单 seed，方向性） |
| **Recommended** | 上面 + s1 全 7 臂 300k + s1 1M A/B/C + 5-seed 300k（4 臂） | ~35–45 | 可配对的组合增益 + 5-seed 方向统计 |
| **Full** | 上面 + 5-seed 1M（3 臂）+ 双 backbone 全跑 + H4ch 桥接 + VSRG + 2 个 pretrain seed 复核 | ~80–110 | 强确认 + 主次决策 + 外部效度 |

按新账号 A800 队列中位等待 ~3.5 h 设计：300k 臂 1–1.5 h、1M 臂 2.5–4 h（按 D 协议实测
20,600 step / 35:51 ≈ 9.6 step/s 折算；含数据时间取上界），用 12 h 分区与 array 减少提交次数（配额问题），
并记录每个 sbatch id + sacct（旧线有 id 丢失的教训）。预计 wall-clock：Minimal ~3–5 天，
Recommended ~1–2 周（取决于队列窗口与本地 CPU 串行工作）。

### 5.3 快速 pilot（可选，2-3 GPU-h，先于 T1）

用新账号上**现成的 a19d D ckpt** 在 **set-P4 s1** 上跑 2 个臂（a19d+rank、a19d+rank+mean），
300k views + 本地 teacher 签名：作用只是验证“attr 窗口 + 评测 + teacher aux”全链路，
并给 attr 原生协议下的早期信号；**不是决定性证据**（train 块小、teacher 弱、只有 a19d）。
若 a19d ckpt 路径在新账号不可用/损坏，跳过，不影响 Track A。

### 5.4 并行 Track B（便宜、服务主次决策）

| 项 | 做法 | 成本 | 产出 |
|---|---|---|---|
| set-P4 5 seeds | 本地生成 `step1_mclean25_p4sets_cached` seeds 2-10（已验证可跑，~秒级）→ 对现有 a0d/a17d/a19d/a20d/a21d 内容表跑 `run_p2_p4_multiseed --seeds 1..5` | 本地 CPU 数小时 | attr 线 5-seed mean±sd，补 G2 门槛 |
| shuffle 负对照 | 新账号提交 a20shuf train（~30 min）+ extract + set-P4 probe | ~1 GPU-h + CPU | 回答“通道数/容量伪迹” |
| a19d VSRG benchmark | 已在跑（14131092/93），watcher 会写 STATUS | 0 | a19d/a20d 主次关键输入 |
| mapper-disjoint（可选） | a0d+赢家 2 臂重训+probe | ~1.5-2 GPU-h | 排除同 mapper 风格泄漏 |

---

## 6. 风险与回退

| 风险 | 概率/影响 | 缓解 |
|---|---|---|
| 新账号配额/排队再次卡住 | 中/高 | 所有新工作只投新账号；array 批量提交；预写 retry watcher；先用 30 step 烟测确认 env |
| 旧账号不可读导致 8ch anchor 必须重训 | 确定/低 | H4c 的 a0d 重训已包含；不依赖旧产物 |
| H4c 池缩 22.5% 削弱 attr/teacher 效应 | 中/中 | 预注册 H4ch 灵敏度（chart-clean）只在需要时跑；所有比较都在同协议内配对 |
| H4c 下 teacher QA 不过（546k rows 拟合 mf_dot 偏弱） | **低**（s1–5 已实测全过，Δ −0.0228…−0.0253） | T0 保留 QA JSON；若后续换协议再审 |
| teacher 与 attr 信息冗余（C≈B） | 中/中 | 这是可发表的负结果；报告可加性分解，组合仍按 C vs A 报告 |
| finetune 覆盖 attr 特征（遗忘） | 低/中 | 主用 E1 的 5e-5；pilot 加 1e-4 灵敏度；必要时冻结更多层 |
| 5 seeds 只重采样玩家侧/val，pretrain seed 固定 | 确定/中 | 预注册估计量；可选给赢家臂加 2 个 pretrain seed（+~5–8 GPU-h） |
| H4c 与 E1/E3 不同口径（pool 12,767 vs 20,584；finetune 546k vs 846k） | 确定/中 | 桥接臂 a0d_Hpool；历史数字只作外部参照；**不写“复现”** |
| checkpoint 体积/新账号 home 配额（~1 GB/run × ~40） | 高/中 | §4.2 保留策略：只留 d_test/metrics，删除 run ckpt，赢家转 scratch |
| 多个不相等 pair/ceiling 混用 | 低/高 | 只用 `behavior_arm_eval.py` 的断言路径；每个 seed 重建 ceiling cache |
| 本地盘/内存不足 | 中/低 | 抽取后只 pull 45MB 内容表与 d_test；benchmark fit 串行；清理 /tmp |
| 结果不能产品化 | 确定/低 | 组合是研究结论；产品 a20d sha 绑定链保持冻结，见 §7 |

---

## 7. 边界：和产品/部署的关系

- 已发布/部署的 DCR 方法是 **a20d 全图产品 ckpt（sha256 绑定）+ 514d linear_extra 头 + isotonic 校准 +
  MMA release**（`deploy/mma/build.py` 硬校验 model_id/content sha）。组合实验不改动这条链。
- 组合方法只是 rank-NLL 研究；若要产品化，需要重训产品 encoder（全图）、重编码 85 个 reform anchors、
  重拟头/校准、重出 release —— 属于后续独立任务，不在本方案范围。
- 若最终主 backbone 从 a20d 换成 a19d，产品侧同样需要新内容表/新校准；先完成研究结论再讨论。

---

## 8. 待确认的问题

1. **主协议**：认可用 H4c（H4+mapset-clean，重训 3 个 30 min backbone）作为组合主协议吗？
   还是希望优先在 attr 原生 set-P4 上做（接受 162k train 行与 1.15M comparisons 的功效限制）？
2. **预算**：先跑 Minimal（~10–12 GPU-h）拿方向，还是直接 Recommended（~35–45 GPU-h）？
3. **a19d/a20d**：两者都在 pilot 里跑（多 2 个 run），还是等 a19d VSRG + shuffle 结果再选一个跑？
4. **Track B**：是否同时并行补 attr 线的 set-P4 5 seeds 与 a20shuf 负对照（便宜，且是主次决策的输入）？
5. **执行时机**：现在就开始 T0 本地准备工作（不占 GPU、不碰旧账号），等新账号窗口再提交 GPU 吗？

---

## 附录 A：本地预演结果（2026-11-26，只写 /tmp，未改数据/代码）

| 项 | 结果 |
|---|---|
| H4 重建 s1 | 846,065 / 89,912 / 136,670 行（train/val/test），与 E1 文档差 ~0.01% |
| H4c s1 | train 546,289 行 / 13,651 图；val 55,379 / 1,546；test 136,670 / 1,362；train∩test mapsets/charts/players = 0 |
| H4c s2–5 | train 529,460–546,116 行、13,726–13,835 图；test 136,740–137,914 行 / 1,358–1,363 图；mapset overlap 0 |
| H4c teacher QA s1–5 | Δ(mf_dot−bias) = **−0.02525 / −0.02496 / −0.02517 / −0.02283 / −0.02308**；签名覆盖 13,651–13,835 train 图；~35 s/seed（本地 CPU） |
| val-only-player 行 | s1 98 行 / 95 players；s2–5 117 / 122 / 90 / 112 行（0.16–0.19%）→ 脚本内删除 |
| set-P4 seeds 2+ | 本地生成通过：s2 train 156,151 行 / 2,996 图；test 82,830 行 / 1,935 图 |
| 预训练池 | 12,767 = 16,487 − 3,720（与 H4 test 同 set）；H4 eval 的 1,030 张在 D pretrain 池、335 张在 D eval 池 |

> 这些预演只用于验证 T0 可行性与 QA 数字；正式产物仍按 §3.1/§4.2 的命令生成到 repo 路径。

---

## 附录 B：E1×E3 的方法级结合（2026-11-26 追加；替代“两个 head 加 loss”）

### B.0 一句话

把 E3 从“图表级签名/均值回归”改造成**配对级教师软标签**：E1 的 BT 目标保持原来的单位和主导地位，
E3 只提供同一 pair 上的**人群偏好概率**与**置信度**；player 分歧不当作要保留的目标（对全局 rank-NLL
没有直接监督意义），而当作软标签/置信度的信息来源。

### B.1 为什么不是两个 head 相加

- E3 已有结果：mean 有效（−0.0132）、full（64 维签名）比 mean 差 **+0.0071**、shuffled 比 rank 差 +0.0038。
- 机制解释：
  1. 评测是**全局 d** 的 BT NLL → player-specific 签名没有直接监督目标；把它塞进 64 维 MSE 只会让
     表示去拟合 player 总体的结构/风格（与 attr 线的风格泄漏证据同向）。
  2. 两个 head、两条 loss 在 pooled 512d 上争容量；λ=1 时 64 维 MSE 可能压过 rank（E3 文档自己的解释）。
  3. 图表级 mean 目标与 BT 的单位不一致（绝对难度 vs 成对差），必须结合到**同一个 d** 上才不含糊。
- 因此结合点应该是**同一个 d、同一个 pair**，而不是两个 head 的 loss 相加。

### B.2 诊断（H4c s1 的 mf_dot 教师；本地 2026-11-26 实测，pair-holdout 的 held-out pair）

| 量 | 值 | 含义 |
|---|---|---|
| teacher 完整 pair 预测（bm+player 项） | **BCE 0.5806 / acc 0.724** | 教师对“该玩家在两张图里更偏好哪张”有强预测力 |
| 只用 chart 项（bm diff） | BCE 0.6231 / acc 0.682 | 教师信号大部分是图表级难度 |
| panel 均值（K=64 ref 平均后的概率） | BCE 0.6222 / acc 0.683 | **player 分歧在“人群概率”上几乎被平均掉** → 不应作为 64 维目标保留 |
| 图对的 player 项 sd / \|mean\|（中位） | 0.289（mean\|mean\| 0.307，sd 0.091） | 个体偏好差异很大，但人群平均后抵消 |
| \|π−0.5\|<0.1 的 pair 占比 | **76.5%** | E1 的大多数 hard pair 标签在人群意义上接近 50/50，硬标签方差极大 |
| 近 tie 桶里 hard y 与人群多数不一致率 | 40.4% | 近 tie pair 的硬标签几乎随机；软标签/置信度最该在这里起作用 |
| teacher_mean vs held-out 平均 ACC loss 相关 | 0.36 | 图表级难度先验有效 |

结论：E3 对 E1 的真正价值是 **(a) 去噪的人群偏好概率** + **(b) 每个 pair 的不确定性/置信度**，
而不是“保留玩家分歧”。

### B.3 推荐做法：配对级软标签蒸馏（P1）

对 E1 采样到的同玩家 pair (u,i,j)（train players 都在教师词表里）：

- teacher logit（bm/bu 在 within-player 差里抵消）：
  `ℓ_uij = (bm_j − bm_i) + ⟨P[u], C_j − C_i⟩`
- player 条件软标签：`π_uij = σ(ℓ_uij / τ)`
- panel 软标签（可选）：`π_panel,ij = (1/K) Σ_k σ((bm_j−bm_i) + ⟨P[r_k], C_j−C_i⟩)`
- 置信度：`c_ij = 1 − 2·min(π, 1−π)`（或 panel sign 一致率 / logit 方差）
- 目标：
  `L = mean_pairs BCE(σ(d_j−d_i), y_hard) + λ_s · mean_pairs c_ij · BCE(σ((d_j−d_i)/τ), π)
      [+ λ_m · mean_charts (d_m − teacher_mean_z_m)²]`
  等价于把 hard target 平滑为 blended target `(1−α)y + απ`，`α = λ_s/(1+λ_s)`；
  实现上可以直接改 `bt_loss` 的 target。
- 默认 τ=1、λ_s=1、λ_m=0.5（都做消融）。
- 为什么合理：对全局 d，按 player 分布取期望的最优解是 `σ(Δd*) = E_u[π_uij]`（人群偏好概率）；
  hard 标签是这个量的**高方差单样本**。E1 保持主导，E3 只做方差缩减（soft + confidence），
  不引入 64 维目标、不引入第二 head。

### B.4 变体（按推荐顺序）

1. **P1a**：pair-soft（player 条件 π_uij），无 panel、无 mean 锚 —— 最纯的 E1×E3 融合。
2. **P1b**：pair-soft + 共享 d 的 mean 锚（**推荐主臂**）——兼顾 E3-B1 已验证的图表级先验。
3. **P1c**：pair-soft（panel 目标）+ 置信度加权 —— 用 E3 参考玩家面板，不要求 train player 在教师词表，
   对 cold-player/换数据集更稳。
4. **P1d**：教师作为额外 pair 生成器（data augmentation）：对采样到但缺 within-player 对的图对，
   用 panel 生成伪 pair，低权重加入 —— 提升冷图覆盖。
5. **P2（token 级，只在 P1 成功后做）**：a19d token 流上做 reference-player query cross-attention
   （K 个 query slot 对 token 做 attention pooling → 每 slot 一个相对难度 logit），把 panel pair 概率
   作为蒸馏目标；E1 的 d 用同一 token 流的 pooled/attention 表示。它能让 E3 直接塑造 token
   （对应“token 流特征”），但 B.1 的教训说明风险高，应作为第二阶段。
6. **P3（模型级，仅当目标改为 player-conditioned）**：`d_{u,m} = d_m + ⟨q_u, g_m⟩`，q_u 只在 train
   players 上学习（L2/零均值约束），E3 签名蒸馏到 g_m，评测用 d_m（test 新玩家没有 q_u）。
   这把“保留玩家分歧”变成有消费者的结构，但不服务当前全局 rank-NLL，属于换目标的研究分支。

### B.5 实验与判定（叠加在 H4c 协议上）

- pilot（s1，300k views）：A（E1 hard only）/ B1（+ 独立 mean head，复现 E3-B1）/
  C1（+pair-soft π_u）/ **C2（+pair-soft + mean 锚，主推）** / C3（+panel π）/
  C4（+naive 64d head，对照）/ 两个 placebo（chart-shuffle、player-shuffle P 行）。
- 判定：C2 vs A、C2 vs C1、C2 vs B1；主门 C2−A ≤ −0.005 且两个 CI 排除 0；
  chart-shuffle placebo 应显著变差；player-shuffle 若只损失一小部分 → 信号主要是图表级（符合 B.2），
  反之则说明确实利用了 player 结构。
- **分层分析（关键）**：按 \|π−0.5\| 分桶报告 ΔNLL —— 若 soft-label 收益集中在近 tie 桶，
  就验证了“去噪”机制；否则说明是别的机制。
- 消融：τ ∈ {0.5,1,2}、λ_s ∈ {0.25,0.5,1}、α、置信度 on/off、mean 锚 on/off、
  two-stage（先 soft 后 hard）vs joint。

### B.6 实现改动（在 §4.1 基础上）

- 教师 npz：`step2_predict.py --models bias,mf_dot --dim 8 --save-preds`（E3 的
  `step2_teacher_signature.py --fit` 已经产出；需要 P/C/bm/bu 与 ref ids）。
- `step2_chart_encoder.py` 新增：`--teacher-npz`、`--pair-soft-weight`、`--pair-soft-temp`、
  `--pair-soft-source {player,panel,both}`、`--pair-soft-confidence {none,agreement,abslogit}`、
  `--mean-anchor-weight`。
- `build_batch` 里把 row 的 `player_id_base` 带进 rows；对 pair 查 P/C/bm（O(1)），missing 时 mask。
- 单元测试：合成 npz 的 π 与手算一致；missing mask；blended target 与 λ 等价；temperature；
  置换后 target 相关≈0。

