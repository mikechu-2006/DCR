# Full-chart frozen probe 计划（2026-11-29）

> **状态**：已执行（2026-11-29），**负结果**；见 [docs/full_chart_probe.md](../full_chart_probe.md)。不继续 full-chart fine-tune。追加的 track-collapse（B4）同样为负（两两平均 +0.0068，全塌缩 +0.029），见报告 §2.5。
> **目的**：用约 **7–10 GPU-hours**（含 B1r 复现；跳过 B1r 则 4–6）判断“全曲 / 跨窗口上下文”是否值得后续 **20–50 h** 的 full-chart fine-tune；不训练 encoder，只冻结 a20d，提取 content，拟合 train-only 线性头。
> **关联**：rank-v1（[docs/rank_protocol.md](../rank_protocol.md)）、H4c P4、现有 `Linear` / `T_conv` / `T_patch` 臂。

---

## 0. 一句话

冻结 H4c a20d 预训练 encoder，把整首谱面截断到 **19,200 token（24×16 s = 6.4 min）**，用 **384+384 双向局部滑窗**（每 token 看 769 个位置）前向，得到 chart vector；用与 `Linear` 臂完全相同的 train-only 线性头打分；和现有冻结 24 窗 `Linear`（pair NLL **0.580081**）比较。

先验证“上下文有没有用”，再决定是否花 20–50 h fine-tune。

---

## 1. 背景与已知数字

- 当前干净 content-only 结果（H4c s1，1M，rank-v1，β 在 val 拟合）：

| 方法 | pair NLL | 说明 |
|---|---:|---|
| `Linear`（冻结 a20d 24 窗 content + 线性头） | **0.580081** | 本 probe 的直接基线 |
| T_conv（20ch random init，full FT，1M） | **0.568487** | 当前最好干净 content-only |
| C（a20d 预训练 + top-4 FT，1M） | 0.572325 | 预训练 fine-tune 参照 |
| D（a20d 预训练 + teacher aux，1M） | 0.568524 | 与 T_conv 打平 |
| 项目 ceiling（自由 per-chart b，strict-pair） | 0.513483 | 参考上界 |

- H4c test 图长分布（`window_coverage.parquet`，1,362 图）：
  - >3 min：534 图；>4 min：301；>6.4 min（>24 窗）：**39**；>10.9 min：5；最大 20.8 min。
  - 19,200 token 的 cap 与当前 `max_windows=24` 的覆盖完全一致，只截断这 39 张。
- 当前 eval 是 24 个独立 16 s 窗 + 加权 mean；本 probe 是“同一批帧，一次前向 + 滑窗 attention + token 级 mean”，覆盖率相同，token 数相同（19,200），FFN 成本相同；差别只在 attention mask / PE / 是否跨窗。

---

## 2. 假设与对照

| 编号 | 输入 / mask | 回答的问题 | 成本 |
|---|---|---|---:|
| **B0** | 现有 checkpoint，24 窗 vs `--max-windows 0` | 曲尾覆盖有没有用（只影响 39 张 >6.4 min 图） | ~10 min |
| **B1** | 现有冻结 24 窗 content（`Linear`） | 基线 0.580081 | 0 |
| **B1r** | 用新 extractor 重新抽 24 窗 content（每窗 0..799 PE，800-token full attention） | extractor 是否复现 B1；否则后面不可信 | ~2–3 h |
| **B2** | 全曲 19,200 token，连续 PE，16 s block-diagonal | 全曲输入/PE 本身有没有用 | ~2–3 h |
| **B3** | 全曲 19,200 token，连续 PE，滑窗 384+384 | 跨 16 s 边界有没有用 | ~2–3 h |
| **B4**（可选） | 全曲 19,200 token，24 窗独立 PE | 把 PE 效应和 full-chart 输入拆开 | ~2–3 h |

判读：

- **B3 − B2** = 跨边界收益（核心）；
- **B2 − B1** = 全曲输入 / 连续 PE 的收益；
- **B0** = 曲尾覆盖率收益（和上下文无关）；
- **B1r** 是 extractor 的正确性校验，必须先做。

---

## 3. 实现

### 3.1 模型：只换 attention mask / PE

- 新增 `attn_mode: window24 | blockdiag | sliding`、`window: 384`、`max_frames: 20480`；stem、12 层 trunk、FFN、norm、pooling、head 全部不变。
- 用自定义 pre-norm block，参数名与 `nn.TransformerEncoderLayer` 对齐：
  - `self_attn.in_proj_weight/bias`、`self_attn.out_proj.weight/bias`、`linear1/2`、`norm1/2`；
  - 确保 `last.pt` 能 `strict=True` 加载；不能加载就先修 key mapping，再跑。
- Attention：
  - 优先 **FlexAttention `BlockMask`**（torch 2.5.1）：
    - sliding：`abs(q-k) <= 384`；block=128；
    - blockdiag：`q//800 == k//800`；
    - 合并 `valid_out` padding mask，pad token 不能被 attend；
    - block 对齐后实际窗口可能不是精确 769，文档记录实际 mask。
  - Fallback：`F.scaled_dot_product_attention` + banded mask（显存大，只用于 smoke/短图）；或 `xformers` memory-efficient attention。
- PE：`SinusoidalPositionalEncoding(dim, max_len=20480)`；B2/B3 用连续位置 0..L-1；B4 用每窗 0..799；B1/B1r 用每窗 0..799。
- 不需要改 `checkpoint.py`（PE 非持久；attention 参数名不变）。

### 3.2 数据：full-chart 构建

- 在 `ChartCache` 加 `build_full(cid, max_frames=38400)`：
  - `build_window(events, 0, 38400, ...)` + `build_attribute_window(attrs, 0, 38400, ...)`；
  - `valid = min(n_frames, 38400)`；不足补零；`valid_out = (valid+1)//2`；
  - 截断策略和当前 `window_starts` 的前 24 窗一致（0..38,400 帧），不随机/不居中。
- 抽取时 batch 1–2 张图；按长度 bucket；记录 padding 比例。
- 全曲 tensor 20×38,400 float32 ≈ 3 MB/图；20,832 图不要一次性缓存。

### 3.3 抽取脚本

新建 `scripts/extract_full_chart_content.py`：

1. 加载 `runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt`（H4c-clean 预训练，**不是** prod/transductive 表）；
2. 构建模型，`--attn-mode`，`strict=True`；
3. 每张图：full-chart forward → 有效 token 均值 → L2 → 512d；
4. 输出 parquet：`beatmap_id, embedding`（embedding 为 512-float array；`step2_cm3p_rank.py:_load_content` 默认找 `embedding/element/vector`）；
   - `data/processed/chart_content_d2v_a20d_full_blockdiag.parquet`
   - `data/processed/chart_content_d2v_a20d_full_sliding.parquet`
   - `data/processed/chart_content_d2v_a20d_full_window24.parquet`（B1r）
5. 只做 forward、no_grad、bf16；每 100 张图记录耗时/峰值显存；
6. 校验：20,832 行、无 NaN、chart 覆盖 100%；抽 5 张图与 `-mclean` 24 窗 content 对比（B1r 应接近；B3 应有差异）。

### 3.4 线性头

- 复用 `scripts/step2_cm3p_rank.py --model linear` 的 `_load_content` + `fit_linear`；
- 只用 H4c **train rows**；z-score 在 train charts 上算；
- 目标：聚合 pair 计数的 exact BT NLL + L2 `lam=1e-3`；
- 与 `Linear` 臂完全一致：`--content-col embedding`、`--lam 1e-3`、seed 0、**全量 36.9M 比较**（`Linear` 的 `train.json`: n_train_comparisons=36,904,129，约 584 s CPU）；
- 不要用 `make_full_p4_scores.py` 的 2M 抽样，那是内容头（CM3P/D2V）的另一套拟合；
- 给 val/test 每张图打分，写 `d_val/d_test`。

### 3.5 评测

- 把 B2/B3 列写入 `results/unified/full_p4_s1/scores_fullprobe.parquet`（或先并入 `scores.parquet`，验证后再改主表）；
- 跑：

```bash
python scripts/rank_metric_suite.py \
  --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores_fullprobe.parquet \
  --out results/unified/full_p4_s1/metrics_fullprobe.json \
  --out-csv results/unified/full_p4_s1/metrics_fullprobe.csv
```

- 报 pair/record/macro、lw、β、coverage；
- 子集：>3 min（534 图）、>6.4 min（39 图）、<2 min（395 图）；
- 配对 Δ 用 **player_id_base cluster bootstrap**；写 `scripts/rank_subgroup_delta.py`（复用 `dcr.rank_metrics` 的 pair table + β），不改主表协议。

---

## 4. 步骤

1. **B0 覆盖率**（最便宜，先做）：
   对现有 T_conv checkpoint 跑 `--score-only --max-windows 0`，和 24 窗对比；只报 39 张 >6.4 min 子集和整体。
2. **实现 + smoke**：
   自定义 block + FlexAttention；1 张图验证 mask/PE/加载；测 19,200 token 显存/耗时；确认 `flex_attention` 可用。
3. **B1r 复现**：
   新 extractor 抽 24 窗 content，拟合头；应复现 `Linear` 0.580081（±0.002）。不复现就先修 extractor，不要跑 B2/B3。
4. **B2/B3 抽取**：
   两张卡并行，各约 2–3 h；先抽 100 张图 sanity check，再全量。
5. **头 + engine + 子集**：
   CPU 分钟级；对比 B1/B1r/B2/B3。
6. **决策**：见 §6。

---

## 5. 计划命令（脚本待实现）

```bash
# B0：24 窗 vs 无 cap，同一 checkpoint
python scripts/step2_chart_encoder.py --task rank --score-only \
  --checkpoint runs/d2v_e1_e3/h4c/a20d/train/T_conv/s1/last.pt \
  --config data2vec_main/configs/audio_style_a20_rand.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --rank-weighting pair --osu-dir data/osu_cache \
  --max-windows 0 --repeat-eval 2 --device cuda --seed 0 \
  --out-dir runs/d2v_e1_e3/h4c/a20d/1m/T_conv/s1_nocap

# B1r/B2/B3：冻结 a20d 抽 content（待实现脚本）
python scripts/extract_full_chart_content.py \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --osu-dir data/osu_cache --max-frames 38400 --max-tokens 19200 \
  --attn-mode window24 --batch-charts 2 \
  --out data/processed/chart_content_d2v_a20d_full_window24.parquet
# 同命令改 --attn-mode blockdiag / sliding、--window 384

# 线性头：与 Linear 臂同协议
python scripts/step2_cm3p_rank.py --in data/processed/step1_h4c_s1.parquet \
  --content-path data/processed/chart_content_d2v_a20d_full_sliding.parquet \
  --content-col embedding --model linear --lam 1e-3 --seed 0 \
  --out-signals results/unified/full_p4_s1/scores_fullprobe_sliding.parquet \
  --out-json results/unified/full_p4_s1/scores_fullprobe_sliding.json

# engine
python scripts/rank_metric_suite.py \
  --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores_fullprobe.parquet \
  --out results/unified/full_p4_s1/metrics_fullprobe.json \
  --out-csv results/unified/full_p4_s1/metrics_fullprobe.csv
```

> 注：`Linear` 臂用 `step2_cm3p_rank.py` 全量 36.9M 比较、约 10 min CPU；不要套用内容头的 2M 抽样，否则和 `Linear` 基线不可比。

---

## 6. 成功判据与决策

1. **B1r 必须先复现 B1**：|NLL(B1r) − 0.580081| ≤ 0.002；否则 extractor/模型加载有问题，B2/B3 不可信。
2. **B3 比 B1 好 ≥0.002 pair NLL**（≤0.5781），且 >3 min 子集改善、<2 min 不回退（≤0.002）→ 值得规划 full-chart fine-tune（先 300k，再 1M）。
3. **B2 好、B3≈B2** → 收益来自全曲输入/PE，不是跨边界；下一步先改 PE/输入，不急着上滑窗 fine-tune。
4. **B3≈B1 或更差** → 冻结表示下全曲上下文没用；不建议花 20–50 h fine-tune，优先别的方向。
5. **B0 显示 39 张长图明显改善** → 覆盖率本身有价值，可先做“无 cap + 24 窗”这个更便宜的改动，不必上 full-chart。

注意：这是**冻结 probe**，encoder 没在滑窗/连续 PE 上训练过；负结果不能 100% 否定 fine-tune 后的潜力，但正结果足以支持继续。

---

## 7. 成本

| 阶段 | GPU | 时间 |
|---|---|---:|
| B0 覆盖率 | 1×A800 | ~10 min |
| 实现 + smoke | 1×A800 | 0.5–1 h |
| B1r 抽取 | 1×A800 | 2–3 h |
| B2 抽取 | 1×A800 | 2–3 h |
| B3 抽取 | 1×A800 | 2–3 h（可与 B2 并行） |
| 头 + engine + 子集 | CPU | <1 h |

合计 **约 7–10 GPU-hours + 1 天工程**（若跳过 B1r 则 4–6 GPU-hours）；远低于 full-chart fine-tune 的 20–50 h。

---

## 8. 风险与回退

- **FlexAttention 不可用/不稳定**：fallback 到 SDPA + banded mask（只跑短图）或 `xformers`；先 smoke 确认。
- **PE 外推**：固定正弦 PE 在 19,200 位置上没训练过，B2/B3 可能都掉点；这正是 B2 vs B1 要回答的。若 PE 是瓶颈，下一步试 RoPE/ALiBi。
- **padding/mask bug**：单图单位测试 + B1r 复现；blockdiag 在 B1r 下应复现 0.5801。
- **显存**：19,200 token 若用 dense mask 会爆；必须 FlexAttention/block-sparse；batch 1 起步。
- **数据吞吐**：20,832 图全曲解析可能 CPU-bound；先测 100 张图的吞吐，再估全量。
- **checkpoint 路径**：本地副本可能没有 `runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt`（B1r/B2/B3）和 `runs/d2v_e1_e3/h4c/a20d/train/T_conv/s1/last.pt`（B0）；在 HPC 上跑，或先同步。

---

## 9. 交付物

- `scripts/extract_full_chart_content.py`
- `data/processed/chart_content_d2v_a20d_full_{window24,blockdiag,sliding}.parquet`
- `results/unified/full_p4_s1/scores_fullprobe.parquet`
- `results/unified/full_p4_s1/metrics_fullprobe.json/csv`
- `docs/full_chart_probe.md`：B0/B1/B1r/B2/B3 对比、长图子集、吞吐/显存、决策（继续 fine-tune / 停止 / 改 PE）
- 若正结果：一页 follow-up fine-tune 计划（先 300k，再 1M）。

---

## 10. 追加实验：track-collapse（B4，已执行，负结果）

把 K 个 16 s 窗当轨道，共享预训练 stem 后在 **trunk 之前**按 G 条轨平均，trunk 始终 800 token + 预训练 0..799 PE（绕开 PE 外推）。

| 臂 | G | cap | pair NLL | Δ vs Linear |
|---|---:|---:|---:|---:|
| `Linear`（24 窗） | 1 | 24 | 0.580081 | — |
| `trackg2` | 2 | 无 | 0.586891 | +0.00681 |
| `trackmean24` | K | 24 | 0.609837 | +0.02976 |
| `trackmean` | K | 无 | 0.609037 | +0.02896 |

结论：随 G 单调变差，**提前平均是死路**；代价几乎只随独立 800-token 序列条数变化，learned pool（B4b）不能增加条数，故不跑。去 24 上限只值 −0.0008。详见 [docs/full_chart_probe.md §2.5](../full_chart_probe.md)。

---

## 11. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-29 | 首版：B0–B4 对照、19,200 cap、384+384 滑窗、冻结 probe、成功判据与成本 |
| 2026-11-29 | 追加 B4 track-collapse：G=2 / 全塌缩（含无 cap），负结果；记录“省 attention 不省 token”的结论 |
