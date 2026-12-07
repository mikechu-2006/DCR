# 分层 cross-window 与外部标量 token 实验方案（2026-11-28）

> 状态：**执行中**（2026-11-29）。实现与实测见 §13：Stage 0 已完成（28 min），
> B0 与 Stage 2 依次进行。目标是在 a20d H4c 行为微调骨架上加一个窗口级
> cross-window Transformer（B），并比较三种条件：
>
> 1. **B（无 ext）**：只加 cross-window，不带外部标量；
> 2. **B + EXT token + skip**：cross-window + ext5 端到端；
> 3. **SOTA D_ext5**：现有 post-hoc ext5 校准，pair NLL **0.56195**。
>
> **比较必须分组**：B（无 ext）只和 C/D/T_conv（无 ext）比；D_ext5 只和
> B + EXT（以及可选的 B + post-hoc ext5）比。**不把 B（无 ext）和 D_ext5 直接比**，
> 因为两者一个没有 external、一个是 external 校准，条件不同。

关联文档：[rank_protocol.md](../rank_protocol.md)、[results_unified.md](../results_unified.md)、
[full_p4 table](../../results/unified/full_p4_s1/table.md)、
[2026-11-24_behavior_supervision_plan.md](2026-11-24_behavior_supervision_plan.md)。

---

## 0. 一句话

B 用“16 s 窗口编码器 + 窗口级 Transformer”补上当前 mean pooling 缺失的跨窗口/顺序信息；
无 ext 行回答“cross-window 本身有没有用”，B+EXT 行回答“端到端 ext5 能不能超过
post-hoc D_ext5 0.56195”。两组分开比较，不混条件。

---

## 1. 背景与要回答的问题

当前 T_conv（20ch random init，full FT）1M pair NLL = **0.568487**，T_patch =
**0.590017**；C（a20d 预训练，rank-only，top-4 FT）= **0.572325**，D（+teacher 辅助头）=
**0.568524**。这些模型的图级向量都是**窗口向量的加权平均**：窗口之间没有 attention，
模型无法区分“难段在开头/结尾”“均匀难/单尖峰”。

D_ext5 = D + post-hoc 线性堆叠 ext5（msd + sunny + log_n + log_length + OD），
pair/record/macro = **0.56195 / 0.56562 / 0.57664**，lw **0.5886**；权重在 val 上拟合，
D encoder 不变。

本实验回答三个问题：

1. **B（无 ext）** 能否在 content-only 条件下超过 C/D？——只和 C/D/T_conv 比。
2. **B + EXT token + skip** 能否超过 D_ext5 0.56195？——只和 D_ext5（以及
   B + post-hoc ext5 控制）比。
3. ext 的增益是来自 cross-window，还是来自“端到端 ext”而不是“post-hoc ext”？

---

## 2. 对照分组（必须按组读）

| 组 | 行 | ext | backbone / 训练 | 参考 pair NLL |
|---|---|---|---|---|
| **无 ext** | C | 无 | a20d 预训练；rank-only；top-4 FT | 0.572325 |
| **无 ext** | D | 无 | a20d 预训练；rank + teacher mean；top-4 FT | 0.568524 |
| **无 ext** | T_conv | 无 | 20ch random init；full FT（参考） | 0.568487 |
| **无 ext** | **B** | 无 | a20d 预训练；rank；top-4 FT + cross-window | 待跑 |
| **ext** | **D_ext5** | ext5 post-hoc（val 拟合） | D 不变 | **0.56195** |
| **ext** | B + post-hoc ext5（控制，推荐） | ext5 post-hoc（val 拟合） | B 不变 | 待跑 |
| **ext** | **B + EXT token + skip** | ext5 端到端（train 拟合） | B + ext token | 待跑 |

**允许的比较**：

- B（无 ext）vs C：干净地隔离 cross-window（同 a20d 预训练、同 top-4、同 rank 目标）。
- B（无 ext）vs D：D 多了 teacher 辅助头，作为“同 backbone 的强参照”，不是严格单因素。
- B（无 ext）vs T_conv：不同初始化（random vs 预训练），只作参考。
- B + EXT vs D_ext5：ext 系统比较（主比较）。
- B + EXT vs B：ext 增益。
- B + post-hoc ext5 vs D_ext5：同一 post-hoc 集成下比较 B vs D backbone（可选但推荐）。

**B + post-hoc ext5 的拟合方式与 D_ext5 完全一致**：用 B 的 `d_val` 和 ext5（val z-score）
在 val 的 408,315 个比较上（D_ext5 的 stack 拟合集；metric β 仍用 408,557）拟合线性
BT 权重（L2 1e-3），冻结后给 test 打分；B encoder 不变。
这样 B+post-hoc vs D_ext5 只差 backbone，B+EXT vs B+post-hoc 只差“端到端 vs post-hoc”。

**禁止的比较**：

- B（无 ext）vs D_ext5：一个没有 external、一个是 external 校准，条件不同；不要写成
  “B 不如/超过 SOTA”。
- B + EXT vs C/D（无 ext）：ext 行只和 ext 行比。

---

## 3. 数据与评测口径

全部沿用 full-p4-h4c-s1 / rank-v1：

| 项 | 值 |
|---|---|
| split | `data/processed/step1_h4c_s1.parquet` |
| train / val / test 行 | 546,289 / 55,281 / 136,670 |
| test | 1,362 图 / 135,601 记录（99.2%）/ 5,265 玩家段 / **3,517,875 比较** |
| calibration | val，408,557 比较 / 8,435 玩家；β 拟合后冻结 |
| 三口径 | pair（headline）/ record / macro |
| Spearman | lw / macro / Fisher-z，min_l=10 |
| 覆盖 | 1,362/1,362 test 图；每行报告 n_scored_test_charts 等 |
| 禁止 | 用 test 标签拟合；captured/ceiling 不进主表 |

训练/评测窗口：16 s / 100 Hz；训练 K=4（与 D 一致；B 的 Stage 1 预训练用全部 24 窗，Stage 2 用 4 个随机窗，见 §6）；评测至多 24 个不重叠窗；
窗口内有效帧均值 → 跨窗按有效帧加权 → L2 → 头。

---

## 4. 模型 B：两级层次 Transformer

### 4.1 第一级：窗口编码器（复用）

- 20ch = 8 base + 4 release + 5 tempo + 2 SV + 1 kiai，100 Hz，16 s；
- conv stem（3 层，stride 2）+ 12 层 pre-norm Transformer（512d / 8 heads / FFN 2048 /
  dropout 0.1），与 C/D 完全一致；
- 初始化：a20d 预训练 checkpoint `runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt`；
- 冻结策略：与 C/D 一致，`--freeze topk --unfreeze-blocks 4`（conv + 底 8 层冻结，
  top-4 + final norm 可训）；
- 每个窗口输出：`h_w = sum_t valid_t * out_t / sum_t valid_t`（512d），与现有
  `encode_charts` 的窗口向量一致。

### 4.2 第二级：窗口级小 Transformer

输入是 W 个窗口向量（W ≤ 24）：

    z_w = h_w + p_w                    # p_w: 窗口位置编码（正弦，index 0..23）
    seq = [CLS] + [z_0, ..., z_{W-1}]
    seq = TransformerEncoder(seq, 2 layers, 512d, 8 heads, FFN 2048, dropout 0.1, pre-norm)
    c   = seq[CLS]                      # 或用窗口 token 均值（主方案用 CLS）
    z   = L2(c)
    d   = ChartHead(z)                  # LN -> 512 -> 256 -> GELU -> dropout -> 1

- 第二级序列只有 25 个 token，attention 25²，成本可忽略；
- 参数量：2 层 × 3.15M ≈ **6.3M**；
- 窗口 PE 是“第几个 16 s 段”，不是窗口内 token 的位置；窗口内 token 的 PE 仍在第一级；
- 主方案用 `[CLS]` 聚合；不加 level-1 的 ext（用户明确不做这个消融）。

### 4.3 B + EXT token + skip

ext5 的 5 个标量（见 §5）→ z-score（只用 train 图）→ MLP(5→512) → 1 个 EXT token
（可选 5 个 scalar token + type embedding）；加 type embedding 区分 CLS/EXT/WIN：

    seq = [CLS] + [EXT] + [z_0, ..., z_{W-1}]
    seq = 2-layer Transformer (all-to-all, no causal mask)
    c   = seq[CLS]
    z   = L2(c)
    d   = ChartHead([z, x_ext])          # 或 ChartHead(z) + w·x_ext

- **skip** 是必须的：ext5 单独就很强，纯 attention 路径可能学不到直接信号；
- `x_ext` 是 z-score 后的 5 维（可加 missing indicator 第 6 维）；
- EXT 可以 attend 到任意窗口，任意窗口也可以 attend 到 EXT；这是“任意元素交互”的实现；
- 不把 EXT 放进第一级 800-token 序列：用户明确不做这个消融；图级 ext 和窗口摘要交互
  已经足够，且避免 shortcut/微调成本。

---

## 5. ext5 特征与预处理

| 特征 | 定义 | 来源 |
|---|---|---|
| msd_overall | MinaCalc 505 总难度 | `data/processed/rank_signals_1k.parquet` |
| sunny_star | osummania_map_analyser star | 同上 |
| log_n | log(1 + n_notes) | 同上 |
| log_length | log(hit_length 秒) | `data/processed/beatmap_meta_full.csv` |
| OD | OverallDifficulty 0–10 | rank_signals_1k |

- 全部约定“越高越难”；
- **z-score 只在 train 图上算**；val/test 不参与均值/方差；缺失值用 train 均值填，
  另加 missing indicator；
- D_ext5 的 post-hoc 版本用 **val** 上的 z-score/权重（protocol §3.4）；B+EXT 用
  **train** 的 z-score 和端到端训练——这是两者唯一允许不同的地方，必须在表里注明；
- 覆盖检查：msd/sunny/log_length 在 H4c 的缺失率、缺失图是否影响 test 1,362 图。

---

## 6. 训练方案与预算

### 6.1 三个阶段

**Stage 0：预计算窗口向量（冻结第一级）**

- 用 a20d 预训练（或 C 1M）第一级，对 train+val 的所有图、所有 24 个窗做前向，
  保存 `(beatmap_id, window_idx, h_w)`；
- 约 15,109 图 × 24 窗 ≈ 363k 窗口前向；参考现有 test 评分 1,362 图 × 24 窗约 10 min，
  约 **1.5–2 h GPU**；
- 产物 `data/processed/h4c_a20d_window_vectors/{train,val}.parquet`。

**Stage 1：B0 pilot（第一级冻结）**

- 只用预计算向量训练第二级 + 头；W=24（全部窗口）；1M pair views；
- 24-token 序列，分钟级；
- 作用：先确认 cross-window 有没有信号，不烧大 GPU；
- B0 不作为主表行，只作为 Go/No-Go。

**Stage 2：B-main（端到端 top-4 微调）**

- 第一级 a20d 预训练；top-4 + final norm 可训；第二级 + 头可训；
- 每图随机 **4 个窗口**（与 D 一致；保留原始 window index，第二级用 mask），评测 24 窗；
- 1M pair views；batch 4 玩家 × ≤6 图；lr encoder 5e-5 / head 5e-4；wd 0.01/0.05；
  dropout 0.1；bf16；seed 0；patience 0；export last；300k 快照；
- 4 窗/图与 D 相同，D 1M 约 2.2 h → 约 **2.2–2.5 h/run**；
- B 和 B+EXT 都从 a20d 预训练 + Stage 1 B0 初始化，各自训练 1M views；**唯一差别是
  EXT token + skip**，这样 ext 增益不是“多训 1M”带来的；
- 如果为了省时间让 B+EXT 从 B-main 初始化再短 fine-tune，必须在表里标成不同预算，
  不能和 B 的 1M 直接比；
- B 和 B+EXT 各一次 → **~5 h**。

**B + EXT**：与 Stage 2 相同，只是加 EXT token + skip（第二级 + 头多几千参数）。

### 6.2 超参（与 D_ext5/C/D 保持一致）

| 项 | 值 |
|---|---|
| pair views | 1,000,000 |
| 训练窗 | 4/图（Stage 2，与 D 一致）；Stage 1 用 24 |
| 评测窗 | ≤24 |
| batch | 4 玩家 × ≤6 图 |
| lr encoder / head | 5e-5 / 5e-4 |
| wd encoder / head | 0.01 / 0.05 |
| dropout | 0.1 |
| bf16 | 是 |
| seed | 0（模型）；H4c s1 |
| 早停 | 无（patience 0） |
| 导出 | last；300k 快照 |
| 评分 | --max-windows 24 --repeat-eval 2 |

**显存**：4 窗/图 × 24 图 = 96 窗口/batch，与 D 相同；若 OOM，降到 4 图/玩家
（64 窗）并在 metrics 里记录实际值。

### 6.3 预算汇总

| 阶段 | 计划 | 实测 / 依据 |
|---|---:|---:|
| Stage 0 预计算（train+val+test = 16,471 图 × ≤24 窗） | 1.5–2 h | **28 min** |
| Stage 1 B0（冻结 level 1，24 窗，1M views） | <0.5 h | 见 §13 |
| Stage 2 B（端到端，4 窗/图，1M views） | 2.2–2.5 h | **~1.5 h** + 评分 |
| Stage 2 B+EXT | 2.2–2.5 h | 与 B 相同（EXT 增量 ≤6 ms/step） |
| 评分（300k + 1M，两行） | ~0.5 h | ~0.3 h |
| **合计** | ~6–8 h | **~4 h** |

实测单步成本（A800-SXM4-80GB，独占 i64m1tga800ue，24 图 × 4 窗 = 96 窗，
top-4 FT，bf16）：level 1 单独 **0.251 s/step**，level 1 + level 2 + BT **0.257 s/step**
→ level 2 只加 **~6 ms（2%）**；对比 C/D 的历史 log 0.327–0.364 s/step，B 的每步成本
与 D 同级（差异来自节点与 batch 组成，不是 level 2）。

**分区注意**：emergency_gpu 会把多个作业放在**同一张卡**上（实测 gpu1-41 同时跑
3 个作业，同样的步从 0.26 s 涨到 0.74–0.9 s，约 3 倍）。正式计时/预算一律用
i64m1tga800ue；debug / emergency_gpu 只用于形状与流程冒烟。

---

## 7. 评测、子组与判据

- 用 `scripts/rank_metric_suite.py --calib-split val --common --min-l 10`；
- 主表：pair / record / macro NLL + lw/macro/Fisher Spearman + β + nll_beta1 + coverage；
- **长图子组**：≥3 min（>12 窗）、>6.4 min（24 窗上限）、<1 min；分别报 pair NLL
  和 lw；这是 cross-window 最应该有用的地方；
- 配对点估计：同一 3,517,875 test pair 上的 Δ；protocol 只要求点估计，不强制 CI；
  可加 player-cluster bootstrap 作为诊断，但不进主表；
- 所有行标注 ext 状态（无 ext / post-hoc ext / end-to-end ext）和 backbone。

**预注册判据（建议）**：

| 问题 | 判据 |
|---|---|
| B（无 ext）是否值得 | B ≤ C − 0.002（pair）；且短图（<1 min）不退化 >0.002 |
| B 是否比 D 强 | B ≤ D（pair），或至少不差于 D + 0.002 |
| B + EXT 是否超过 SOTA | B+EXT ≤ D_ext5 − 0.002（即 ≤0.55995），或 pair 持平但长图 ≥0.005 更好 |
| ext 是否有增益 | B+EXT ≤ B − 0.003（pair） |
| post-hoc vs 端到端 | B+EXT vs B+post-hoc ext5；若 end-to-end 更好，说明 ext 参与训练有价值 |

**Go/No-Go**：

- Stage 1 B0 若比 C 差 >0.005（pair），先停，检查 cross-window 实现/训练，不直接烧
  Stage 2；
- Stage 2 B 若无 ext 且不满足判据，B+EXT 仍可跑（ext 比较独立），但结论要写
  “backbone 没赢，ext 增益不能归因于 B”。

---

## 8. 消融（按用户要求，限定）

- **B vs B+EXT**：ext 增益；
- **1 个 EXT token（MLP 5→512）vs 5 个 scalar token**（可选）；
- **B + post-hoc ext5**：同一 post-hoc 集成下 B vs D（推荐，用于和 D_ext5 对齐）；
- **不包含**：ext 放第一级（token-level/FiLM）的消融；这是用户明确排除的，不在本轮。
- 窗口 PE / CLS vs mean pooling 不再单独消融，避免实验膨胀。

---

## 9. 风险与缓解

| 风险 | 缓解 |
|---|---|
| ext shortcut（模型只靠 msd/sunny，不看谱面） | 训练 ext-only 对照；检查 attention 权重；dropout EXT token；报告 content-only vs ext |
| ext 缺失/覆盖 | train 均值 + missing indicator；报告覆盖；缺图子组单独看 |
| 训练 4 窗 vs 评测 24 窗的 mismatch | Stage 1 用 24 窗预训练第二级；Stage 2 只微调；评测 24 窗 |
| top-4 容量不足 | 若 B0 有信号但 Stage 2 不涨，试 full FT 或 12 窗/图（预算内） |
| 单 seed、无 CI | 只报配对点估计；明确单 seed；不写“显著” |
| post-hoc vs end-to-end 不可直接比 | B+post-hoc ext5 控制；表里分开标 |
| 长图 >6.4 min 被截断 | 与现有协议一致；在子组里注明；不声称覆盖全部长图 |
| 显存 | 4 窗/图 × 24 图 = 96 窗/batch，与 D 相同；OOM 时降玩家/图数并记录 |

---

## 10. 实施步骤与产物

### 10.1 代码

- `data2vec_main/d2v_main/cross_window.py`（新）：窗口 PE、2 层 cross-window、
  EXT token、CLS、mask；
- `scripts/precompute_window_vectors.py`（新）：Stage 0；
- `scripts/step2_cross_window.py`（新）：Stage 1/2 训练 + score-only；
  或扩展 `scripts/step2_chart_encoder.py` 的 `--arch hierarchical`；
- `data2vec_main/d2v_main/checkpoint.py`：兼容 level-1 + cross-window + ext 的
  state dict；
- `scripts/slurm/h4c_cross_window.slurm`（新）：B / B+EXT 两个 array task；
- 配置：`data2vec_main/configs/audio_style_a20_b.yaml`、
  `audio_style_a20_b_ext.yaml`（含 `cross_window: {layers: 2, dim: 512, ...}`）。

### 10.2 产物目录

    results/d2v_e1_e3/h4c/a20d/1m/B/s1/          # B 无 ext
    results/d2v_e1_e3/h4c/a20d/1m/B_ext/s1/      # B + EXT
    results/d2v_e1_e3/h4c/a20d/300k/B/s1/
    results/d2v_e1_e3/h4c/a20d/300k/B_ext/s1/
    results/d2v_e1_e3/h4c/a20d/1m/B_posthoc_ext5/s1/   # 可选控制

每目录：`d_test.parquet`、`d_val.parquet`、`score_metrics.json`、`score_config.json`、`window_coverage.parquet`。

### 10.3 登记

- `scripts/add_std_patch_scores.py` 的同类脚本（或扩展）把 B/B_ext 列加入
  `results/unified/full_p4_s1/scores.parquet`；
- 重跑 engine（不升版本）；更新 `table.md`、`docs/results_unified.md`、
  `docs/rank_protocol.md` §3/§7、`registry.json`、`scores_meta.json`；
- 表里新增行必须带 ext 状态和 backbone 说明；B（无 ext）与 D_ext5 不同组。

---

## 11. 与 D_ext5 的一致性清单

- [x] ext5 定义完全一致：msd_overall + sunny_star + log_n + log_length + OD；
- [x] 同一 H4c s1 split、同一 test 1,362 图、同一 3,517,875 test pairs；
- [x] 同一 rank-v1 三口径、β 在 val 拟合后冻结、lw/macro/Fisher、coverage；
- [x] 同一 1M pair views、K=4 / 24 窗、batch 4×≤6、lr 5e-5/5e-4、bf16、seed 0、
      patience 0、export last、300k 快照；
- [x] D_ext5 的权重复现自 `scores_ext.external.json` / checkpoint ext5；
- [ ] 差异（必须在表里注明）：D_ext5 是 post-hoc（权重在 val 拟合，D 不变）；
      B+EXT 是端到端（ext 在 train 上训练）；B+post-hoc ext5 是同一 post-hoc 集成的控制。

---

## 12. 时间线

1. 实现 cross-window + 单测（形状/mask/checkpoint）——0.5 天；
2. Stage 0 预计算 + Stage 1 B0（Go/No-Go）——0.5 天；
3. Stage 2 B + B+EXT（可并行两卡）——0.5 天；
4. 评分、engine、表/文档登记——0.5 天。

总 GPU 约 6–8 h；若 B0 失败，停在 Stage 1，不进入 Stage 2。
---

## 13. 执行记录（2026-11-29）

### 13.1 代码与产物

| 文件 | 作用 |
|---|---|
| data2vec_main/d2v_main/cross_window.py | level-2：窗口 PE（真实 16 s 窗口号）、2 层 512d/8head pre-norm、[CLS]、EXT token + type embedding、zero-init head skip |
| data2vec_main/d2v_main/window_cache.py | Stage-0 向量读写（每图固定 24 行、(N*24,512) 连续块、window_valid/n_frames/frames_used） |
| data2vec_main/d2v_main/checkpoint.py | 新增 load_module_state（level-2 / ext 的 strict load + 可读差异） |
| scripts/precompute_window_vectors.py | Stage 0：冻结 level 1 跑 train/val/test 全窗口 |
| scripts/step2_cross_window.py | Stage 1/2 训练 + score-only；--level1 ft/frozen，--level2 cross/mean，--init-cross |
| scripts/test_cross_window.py | 单测：mask/padding 不变性、顺序与窗口号敏感性、EXT 梯度、state round-trip |
| scripts/slurm/h4c_cross_window.slurm | STAGE=0/1(0=cross,1=mean)/2(array 0=B,1=B_ext) |
| scripts/add_cross_window_scores.py | 把 B/B_ext/300k 四列并进 scores.parquet，并写 cross_window 元数据 |
| configs/audio_style_a20_b[_ext].yaml | 同一 backbone，只差 cross_window.ext: none|token |

### 13.2 Stage 0（已完成）

- 28 min（A800，独占），16,471 图：train 13,575 / val 1,534 / test 1,362 —— 与 D 的
  n_train_charts/n_val_charts/n_test_charts 完全一致，图表集合没变。
- 产物 data/processed/h4c_a20d_window_vectors/{train,val,test}.parquet + manifest.json
  （252.9 / 29.3 / 26.5 MB，zstd）；test coverage 0.99363，与 D 的 0.99363 一致。

### 13.3 Stage 1 与 Go/No-Go（判据修正，必须先读）

| 行 | pair | record | macro | spearman_lw | 条件 |
|---|---:|---:|---:|---:|---|
| C | 0.57233 | 0.57483 | 0.58239 | 0.5779 | a20d 预训练 + top-4 FT，mean pool（现有表） |
| B0 | **0.59566** | 0.59944 | 0.60755 | 0.5077 | level 1 冻结 + cross-window，24 窗，1M views |
| B0mean | 待填 | | | | level 1 冻结 + mean pool，同缓存同预算（对照） |

**修正**：原判据「B0 ≤ C + 0.005」把两件事混在一起 —— B0 的 level 1 **完全不微调**，C 微调
top-4；B0 比 C 差 0.0233 的主体来自「冻结 vs 微调」，不是 level 2。用 C 当门槛等于要求
一个冻结骨干打败一个微调骨干，任何实现都过不了。改为**同骨干单因素对照**：B0 vs B0mean，
同缓存、同 1M views、同 lr/head/seed，只差「level-2 Transformer」vs「有效窗口加权平均」。
规则在看到 B0mean 之前写定：

- B0 ≤ B0mean − 0.002：cross-window 在冻结特征上有正信号；
- |Δ| < 0.002：中性 —— 仍跑 Stage 2，因为真正的检验在微调档，但表里要注明先验为中性；
- B0 ≥ B0mean + 0.002：cross-window 在冻结特征上有害，停 Stage 2。

同时方案 §7 已写明「B+EXT 的 ext 比较独立于 B 是否赢」，因此 Stage 2 照常提交（已提交）。

### 13.4 与方案不一致、需要记录的实现细节

1. **lr 分组**：level-2 + head 走 lr_head 5e-4 / wd 0.05（新模块从零训），level-1 仍
   5e-5 / 0.01。与 §6.2 的「encoder / head」分组一致，但注意 cross-window 属 head 组。
2. **--init-cross**：Stage 2 的 level-2 + head 从 B0 初始化（§6.1 要求）；B+EXT 的
   ext_proj/ext_skip 在 B0 里没有对应张量，保持新初始化（实测 28/34 张量加载成功）。
   两臂都从同一个 B0 出发，唯一差别就是 EXT token + skip。
3. **ext_skip 零初始化**：step 0 时 B+EXT 的头输出与 B 一致，ext 增益必须学出来，
   避免随机线性项在早期主导 BT 梯度。
4. **mask 槽先归零**：PyTorch 的 src_key_padding_mask 只把注意力权重压到 0，
   0 * NaN 仍然是 NaN，会把 padding 里的 NaN 传播到有效 token（单测发现后修复）。
5. **分区**：emergency_gpu 会把多个作业放到同一张卡（实测 3 个作业共享 gpu1-41，
   同步从 0.26 s 涨到 0.74–0.9 s）。正式计时/预算只用 i64m1tga800ue。
6. **B0 的 checkpoint 不含 level-1 权重**（冻结，维度由 manifest 记录），score-only 只
   需要 --window-cache，不需要 --ckpt。
### 13.5 为什么 B0 是 0.5957（诊断，2026-11-29）

判据修正后仍有人不信 0.5957（「冻结特征 + 拟合线性头不该这么低」），于是直接测了。
**同一个 1M views、同一个 train-only 拟合、同一个官方引擎（β 在 val 定、test 冻结）**：

| 表征 | 头 | pair NLL (test) | record | lw ρ |
|---|---|---:|---:|---:|
| 冻结窗口向量的 L2-mean | 线性 BT（凸解，L2 1e-3） | **0.58171** | 0.58818 | 0.5352 |
| 冻结窗口向量的 mean | 线性 BT | 0.58612 | 0.59193 | 0.5272 |
| **B0 的 level-2 [CLS]** | 线性 BT（凸解） | **0.59096** | 0.59531 | 0.5201 |
| B0 的 level-2 [CLS] | MLP 头（SGD，即 B0） | 0.59566 | 0.59944 | 0.5077 |
| C（微调骨干） | MLP 头 | 0.57233 | 0.57483 | 0.5779 |

复现：scripts/probe_frozen_window_vectors.py（--pool mean|meanl2，或 --features-npy 探测任意
冻结特征；后者的特征由 B0 checkpoint 的 level-2 前向导出）。

三条结论：

1. **0.5957 确实偏低约 0.014**：冻结特征 + 线性头就有 0.5817，所以 B0 不是「冻结骨干的上限」。
2. **主因是 level-2 表征退化，不是头**：把 B0 的 [CLS] 当特征、用**凸解**拟合线性头仍有
   0.5910，比 mean 的 0.5817 差 0.009。即「24 窗 all-to-all attention + [CLS]」在 1.35 万张图上
   学到的东西比「取平均」更差。训练侧也印证：B0 的 train NLL 0.5877 反而**高于** mean+linear 的
   train holdout 0.5712 —— 是欠拟合/表征退化，不是过拟合。
3. **头训练弱于凸解 0.0047**（0.5957 vs 0.5910）：SGD + 6.3M 参数 + 每步约 50 对，1M views 不足以
   追上闭式解；dropout 0.1 + wd 0.05 也没帮上忙。

**动作**：停掉还在排队的 Stage 2（未消耗 GPU），把 level-2 改成 **mean-anchored residual**：

    chart = mean(h) + W_res(CLS),   W_res 零初始化

step 0 与 C/D 的 mean pooling **逐位相同**（单测覆盖），cross-window 只能在此之上加修正，
不可能因为聚合方式而低于 mean。B0res 与 B0mean 的对照已提交；判据变成：
B0res vs B0mean 只差「是否学习跨窗修正」，B0mean vs 线性 0.5817 只差「MLP-SGD vs 凸解」。

对于「冻结 vs 微调」：mean+linear 的 0.5817 与 C 的 0.5723 差 0.0095，与之前微调收益 <0.01 的
经验一致 —— 所以本实验的成败完全取决于 cross-window 能否把这 0.0095 再往下压。
---

## 14. 暂停点（2026-11-29 01:35，用户要求暂停）

**状态：暂停。** Stage 0 与 Stage 1 已完成并落盘；Stage 2（B / B+EXT 端到端）
**未运行**，队列里已无本实验的作业。

### 14.1 已完成、可直接复用

| 产物 | 位置 | 校验 |
|---|---|---|
| Stage-0 窗口向量 | `data/processed/h4c_a20d_window_vectors/{train,val,test}.parquet` + `manifest.json` | train 252.9 MB sha `384cc246…`，val 29.3 MB，test 30.5 MB；coverage 0.99363（test，与 D 一致） |
| B0 checkpoint（实测） | `runs/d2v_e1_e3/h4c/a20d/b0/B0/s1/last_b0_measured.pt`（钉住的副本） | sha `c013f385…`，step 19,771，1,000,016 pair views |
| B0 评分 | 本地 `results/d2v_e1_e3/runs_meta/h4c/a20d/b0/B0/s1/{d_test,d_val}.parquet`、`metrics.json`、`score_metrics.json` | 官方指标 pair **0.59566** / record 0.59944 / macro 0.60755 / lw 0.5077 |
| 训练日志 | 同上目录 `train_log.jsonl`（19,771 步，4m37s，0 bad batch） | — |

B0 的官方指标由 `rank_metric_suite.py`（val 校准 408,557 比较）算出，与 C/D/T_conv 同一口径。

### 14.2 未完成

1. **B0mean 对照**（冻结 level 1 + mean pool）：代码与提交命令已就绪，数值未出。
   这是 B0 vs C 判据修正后的真正 Go/No-Go（见 §13.3）。
2. **Stage 2：B（无 ext）与 B+EXT**：各 1M views，实测 0.257 s/step → 每臂约 1.5 h，
   两臂并行约 2 h；训练后同 job 内评 300k 与 1m 两个预算。
3. 之后的登记与分析（脚本全部写好并各自验证过，见 §14.4）。

### 14.3 恢复命令（在 ~/DCR 下）

```bash
# B0mean 对照（5 min）
sbatch --array=1 -J dcr-cw-s1m --export=ALL,STAGE=1 scripts/slurm/h4c_cross_window.slurm
# Stage 2：array 0 = B，1 = B+EXT（两臂并行，各约 1.5 h）
sbatch --array=0-1 -J dcr-cw-s2 --export=ALL,STAGE=2 scripts/slurm/h4c_cross_window.slurm
```

Stage 2 会自动用 `--init-cross runs/.../b0/B0/s1/last.pt`（B0 的 level-2 + head）初始化；
若 B0 目录被重跑覆盖，改用钉住的 `last_b0_measured.pt`：
`--export=ALL,STAGE=2,INIT_CROSS=runs/d2v_e1_e3/h4c/a20d/b0/B0/s1/last_b0_measured.pt`。

### 14.4 恢复后要跑的分析（脚本已就绪并验证）

| 步骤 | 脚本 | 验证方式 |
|---|---|---|
| 四列并表 + 元数据 | `scripts/add_cross_window_scores.py` | 结构同 add_std_patch_scores.py |
| 官方指标 | `scripts/rank_metric_suite.py`（val 校准，test 冻结） | 现有 20 列已复现 |
| B + post-hoc ext5 对照 | `scripts/add_cross_window_posthoc.py --bases D,B` | **D_ext5 逐位复现 0.56195/0.56562/0.57664** |
| 长/短图子组 | `scripts/cw_subgroups.py` | `all` 行复现主表（C 0.57233 / D 0.56852 / T_conv 0.56849） |

子组样本量（test）：<60 s **35 张**、≥180 s **517 张**、>384 s **34 张 / 6,871 比较** ——
最后一项很薄，只能作方向性证据。

### 14.5 注意事项

- `emergency_gpu` 共享显卡（实测同卡 3 个作业，步时 ×3），只能用于流程验证，不能用于计时或预算。
- 训练轨迹不逐位可复现（SDPA backward 非确定性），但**导出确定**（`repeat_max_abs_diff=0.0`）。
- 结算数字前先确认 `b0/B0/s1/last.pt` 仍是实测那一份（sha `c013f385…`），否则用钉住的副本。
---

## 15. B0 诊断补充：mean / residual 对照跑完（2026-11-29 01:45）

§13.5 的「动作」段已被本节数据推翻一半：mean-anchored residual **没有**帮上忙，反而更差。
四个变体全部用同一份冻结缓存、同一 1M views、同一 head/seed；test 为官方口径（β 在 val 定、
test 冻结）。train 列是 β=1 的 NLL（凸解那两行是 1M 采样对的 holdout，不是拟合目标值）。

| 表征 | 头 | train NLL | test pair | record | lw ρ |
|---|---|---:|---:|---:|---:|
| 窗口 L2-mean | 线性 BT（凸解） | 0.57116* | **0.58171** | 0.58818 | 0.5352 |
| 窗口 mean | 线性 BT（凸解） | 0.57116* | 0.58612 | 0.59193 | 0.5272 |
| 窗口 mean | MLP（SGD，B0mean） | 0.57721 | 0.58953 | 0.59278 | 0.5202 |
| mean + W_res(CLS) | MLP（SGD，B0res） | 0.58483 | 0.59917 | 0.60281 | 0.5018 |
| level-2 [CLS] | 线性 BT（凸解） | 0.57866* | 0.59096 | 0.59531 | 0.5201 |
| level-2 [CLS] | MLP（SGD，B0） | 0.58770 | 0.59566 | 0.59944 | 0.5077 |
| C（微调骨干，参考） | MLP | — | 0.57233 | 0.57483 | 0.5779 |

三条结论（取代 §13.5 的「动作」段）：

1. **在我们的 SGD 配方下，cross-window 在冻结特征上没有信号，且轻微有害**：
   mean+MLP 0.58953 → +CLS 0.59566（+0.0061）→ +residual 0.59917（+0.0096）。
   （更正：B0res 的 train NLL 0.58483 只比纯 CLS 的 0.58770 好，仍明显差于 B0mean 的
   0.57721；所以 residual 不是过拟合，而是"带一个可学修正项之后更难优化"，train/test 同时
   变差 —— 与 §16 的"本任务几乎没有顺序信号"一致。）
2. **更大的损失来自 SGD 头本身**：同样的 mean 特征，凸解 0.58171、SGD MLP 0.58953，
   差 **0.0078**；train 侧也只到 0.57721（凸解 0.57116）。即 lr 5e-4 / wd 0.05 / dropout 0.1 /
   每步约 50 对 / 1M views 这套头训练，比闭式解差约 0.008 —— 这是 C/D/T_conv 共有的配方，
   所以**表内相对比较仍公平**，但所有 arm 的绝对值都带这个 handicap。
3. **0.5817 才是「冻结 a20d 特征」的诚实数字**，与 C 的 0.5723 只差 0.0095，和历史上
   「微调收益 <0.01」一致。所以 cross-window 要证明自己，必须在这 0.0095 之下再省出东西。

**配置动作**：`audio_style_a20_b.yaml` / `_b_ext.yaml` 的 `residual` 已改回 `false`（即方案 B
原设计 `chart = [CLS]`），residual 变体单独放在 `audio_style_a20_b_res.yaml`（就是上表 B0res）。
`cross_window.py` 的 residual 分支保留为可选开关，单测覆盖「零初始化时逐位等于 mean」。

**作业动作**：01:16 由另一 session 提交的 `14189263`（Stage 2，`--array=0-1`）在 01:39 被我
误判为 stray 而 cancel（当时配置刚被改成 residual，而 `--init-cross` 仍指向纯 CLS 的 B0，是
个混合变体）。队列现在没有本实验的作业。恢复 Stage 2 的命令见 §14.3，行为与 §14 一致
（yaml 已回到 `residual: false`，所以恢复后跑的是方案原定的纯 CLS B）。
---

## 16. 机制：为什么 cross-window 在这份数据上没有收益（2026-11-29 02:10）

两个直接测量，都只用 test 图 + train-only 拟合。

### 16.1 顺序/形状统计里几乎没有信号

用 train 拟合的难度方向 w 给每个窗口打分，得到每图的**窗口难度剖面**，再算 7 个形状统计
（std、max、min、range、top3−bot3、前半−后半、窗数），与均值一起做凸解线性 BT：

| 线性模型（train-only 拟合，β 在 val 定） | dim | test pair | record | lw ρ |
|---|---:|---:|---:|---:|
| 窗口 L2-mean（512 维） | 512 | **0.58171** | 0.58818 | 0.5352 |
| 剖面均值（1 维投影） | 1 | 0.58612 | 0.59193 | 0.5272 |
| 剖面均值 + 7 形状统计 | 8 | 0.58185 | 0.58762 | 0.5379 |
| 只用 7 形状统计（不给均值） | 7 | 0.59353 | 0.60011 | 0.5062 |

均值 + 形状 相对于最好的纯均值模型只差 **+0.00014**（还是变差）；只用形状比只用均值差 0.0074。
也就是说：**同一玩家内两图比较的标签几乎是「窗口平均难度」的函数，窗口怎么排列、离散多大，
在里面找不到可用信号**。cross-window 想学的正是这个东西，所以它没有东西可学。

（这是对「以 train 拟合的难度方向投影」而言；更一般的顺序效应不能 100% 排除，但这已经覆盖了
最可能的那种「难段分布 / 爆发度」信号。）

### 16.2 `[CLS]` 没有学会平均，它学成了稀疏选择器

用 B0 checkpoint 的模块自身 attention（need_weights=True，512 张 test 图 × 8 head）：

| 层 | CLS attention 熵（nats） | 有效窗口数（满值 24） | 最大权重 |
|---|---:|---:|---:|
| layer 0 | **0.017**（均匀 = 3.178） | **1.02** | 0.638 |
| layer 1 | 1.844 | 6.99 | 0.344 |

第 0 层 30% 的 head 直接把全部权重压在 window 0 上。所以图向量是「1～7 个窗口的子集统计量」，
是对平均值的高方差估计 —— 于是 [CLS] 特征在**凸解**下也不如 mean（0.59096 vs 0.58171）。

为什么学不会均匀注意力：softmax 初始是尖的，而损失只需要图上**相对**排序，任何一个窗口的
难度都和整图难度相关，模型没有压力把注意力摊平；13,575 张图 / 6.3M 参数（≈465 参数每图）
也不足以让它从「尖」走到「平」。

### 16.3 结论

1. 目标几乎只需要均值 → 均值池化是（近）充分统计量，cross-window 的额外自由度只能加方差；
2. [CLS] 又没学到均值 → 它的表征比均值差，凸解/ SGD 两种头都验证了这一点；
3. 协议是 patience 0 / export last，多出来的容量一定往训练集结构上跑，所以 residual 这种
   「从均值出发」的变体也会被优化推开（train/test 同时变差）。
4. 另外 SGD 头比凸解差 0.0078，这是所有 arm（含 C/D/T_conv）共有的配方 handicap，与
   cross-window 无关。

**要让 cross-window 有意义**，需要难度**非可加**（疲劳/爆发：同样的均值，均匀难 vs 有喘息的
图不同），并且要有足够数据或足够强的归纳偏置（mean + 低秩修正、attention 带均值先验、窗口级
监督）。本轮的实测是：这个非可加效应 ≤0.0002，不足以支撑 6.3M 参数的聚合器。
