# Full-chart frozen probe 结果（2026-11-29）

> **状态**：已完成。**结论：负结果。**
> 冻结 16 s 预训练的 a20d encoder，用 19,200-token 全曲 + 384+384 滑窗，线性头从 0.580081 退到 **0.583545**（pair NLL，+0.00346）；block-diagonal 更差（0.584292）。没有达到“B3 比 B1 好 ≥0.002”的判据，**不建议继续 20–50 h 的 full-chart fine-tune**。
> 后续的 track-collapse（把 24 窗当轨道、在 trunk 前平均）更差：两两平均 **+0.0068**，全塌缩 **+0.029**——**提前平均也是死路**（§2.5）。
> 关联：[计划](plans/2026-11-29_full_chart_probe_plan.md)、[rank_protocol.md](rank_protocol.md)、H4c s1。

---

## 0. 一句话

改变全曲输入/连续 PE/mask 后，冻结 encoder 的 content 反而变差；滑窗只比 block-diagonal 好 **0.00075**，远不足以抵消“16 s 预训练 encoder 不熟悉 19,200-token 连续 PE”的损失。曲尾覆盖（B0）本身也只有 **−0.00056**。所以 full-chart 的收益在冻结 probe 上不成立，不支持继续烧 20–50 h fine-tune。

---

## 1. 设置

- Encoder：H4c a20d 预训练 `runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt`，**冻结**；
- 输入：20ch、100 Hz、**cap 24×16 s = 38,400 帧 = 19,200 token @50 Hz**；超过截断；按实际曲长构建（不 pad）；
- PE：连续正弦位置 0..L−1，`max_frames=20480`；B1/B1r 用每窗 0..799；
- Attention：FlexAttention `BlockMask`（block=128）；
  - blockdiag：`q//800 == k//800`；
  - sliding：`|q−k| ≤ 384`（每 token 最多 769 个位置）；
- 池化：有效 token 均值 → L2 → 512d content；
- 头：`step2_cm3p_rank.py --model linear --lam 1e-3`，train-only、z-score over train、全量 36.9M 比较；
- 评测：rank-v1，β 在 val 拟合后冻结；test 1,362 图 / 3,517,875 比较。

---

## 2. 主结果

### 2.1 B1r 校验：新 extractor 复现 `Linear`

| 方法 | pair NLL | record | macro | lw | β(pair) |
|---|---:|---:|---:|---:|---:|
| `Linear`（原始 24 窗 content） | 0.580081 | 0.585856 | 0.602914 | 0.540679 | 1.0250 |
| `window24`（B1r，新 extractor） | **0.580080** | **0.585856** | **0.602915** | 0.540699 | 1.0250 |

`window24` 与 `Linear` 逐位一致（pair Δ −1e−6），且 `step2_cm3p_rank.py` 的 `test_nll` 都是 **0.57837**。**B1r 通过，extractor/头/评测管线可信。**

### 2.2 全曲 mask 对比

| 方法 | pair NLL | record | macro | lw | β(pair) | Δpair vs Linear |
|---|---:|---:|---:|---:|---:|---:|
| `Linear` / `window24`（B1/B1r） | **0.580081** | **0.585856** | **0.602914** | **0.5407** | 1.0250 | — |
| `blockdiag`（B2） | 0.584292 | 0.589727 | 0.603607 | 0.5323 | 1.0096 | **+0.00421** |
| `sliding`（B3） | 0.583545 | 0.589008 | 0.603417 | 0.5357 | 1.0092 | **+0.00346** |

- **B3 − B2 = −0.000747 pair**（滑窗确实比 block-diagonal 好一点），但两者都**差于** 24 窗；
- **B3 − B1 = +0.00346**，未达到“≥0.002 更好”的判据；
- lw Spearman 也从 0.5407 降到 0.5357（B3）/0.5323（B2）。

### 2.3 子集（全局 pair β，不重新拟合）

| 子集 | 图数 | 比较数 | Linear | blockdiag | sliding | Δ sliding−Linear |
|---|---:|---:|---:|---:|---:|---:|
| all | 1,362 | 3,517,875 | 0.580081 | 0.584292 | 0.583545 | +0.00346 |
| <2 min | 395 | 224,443 | 0.605424 | 0.609525 | 0.608775 | +0.00335 |
| >3 min | 534 | 767,997 | 0.565420 | 0.574084 | 0.572043 | +0.00662 |
| >6.4 min | 39 | 7,409 | 0.490273 | 0.559811 | 0.557197 | +0.06692 |

长图子集**没有变好**，反而更差；39 张 >6.4 min 的子集只有 479 个 pair / 7,409 次比较，方差大，但方向一致。

### 2.4 B0：曲尾覆盖（24 窗 vs 无 cap）

| 方法 | pair | record | macro | lw | 覆盖 |
|---|---:|---:|---:|---:|---|
| T_conv 24 窗 | 0.568487 | 0.572205 | 0.584128 | 0.5885 | 15,729 窗 / 0.9936 |
| T_conv 无 cap | **0.567932** | **0.571488** | **0.583555** | 0.5890 | 16,127 窗 / 1.0 |
| Δ | **−0.000555** | −0.000717 | −0.000573 | +0.0005 | +398 窗 |

只有 39 张 >6.4 min 图的 d 变化；整体提升约 0.0006，远小于 B3 的判据。

### 2.5 后续 B4：track-collapse（24 窗当轨道，trunk 前平均）

把一首曲子的 K 个 16 s 窗当作 K 条轨道：共享预训练 stem 逐轨编码，再把每 G 条轨在 **trunk 之前**平均成 800 token，trunk 始终用预训练 0..799 位置。`G=1` 是逐轨（等价 24 窗），`G=K` 是全塌缩。

| 方法 | 轨/组 G | 上限 | pair NLL | record | macro | lw | Δpair vs Linear |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Linear`（24 窗） | 1 | 24 | **0.580081** | **0.585856** | **0.602914** | 0.5407 | — |
| `trackg2` | 2 | 无 | 0.586891 | 0.591666 | 0.606068 | 0.5239 | **+0.00681** |
| `trackmean24` | K | 24 | 0.609837 | 0.614693 | 0.626299 | 0.4673 | **+0.02976** |
| `trackmean` | K | 无 | 0.609037 | 0.613516 | 0.624897 | 0.4711 | **+0.02896** |

- **单调变差**：只把窗两两平均就掉 0.0068，全塌缩掉 0.029；问题在“trunk 前平均”，不在覆盖率。
- **去 24 上限**只值 **−0.00080**（trackmean vs trackmean24），与 B0 的 −0.00056 同量级。
- **表示漂移**：cos(window24, trackg2)=0.883、cos(window24, trackmean)=0.648；分数 Spearman 0.954 / 0.896。
- **成本**：3 个 array task 各 18–19 min（并行），峰值显存 **1.96 GB**；3 个线性头各 ~10 min CPU。约 1 GPU-h + 30 CPU-min。

**因果**：`trackg2`（+0.0068）比 B3 滑窗（+0.00346）还差——两者 token 数/计算量同量级，但 B3 保留全部 token、只把 attention 局部化，`trackg2` 把一半 token 在进 trunk 前就平均掉了。**要省计算应该省 attention，不是省 token。**

**为什么没跑 B4b（可学习 track attention pool）**：pool 只能改变每个时刻各轨的凸组合权重，不能增加“独立 800-token 序列”的条数；实测代价几乎只随序列条数变化（24 条 → 0，12 条 → +0.0068，1 条 → +0.029）。learned pool 仍然只有 1 条序列，最多在 +0.029 上小幅回收，不可能翻盘，故跳过。

---

## 3. 解读

1. **B1r 通过**：新 extractor 的 24 窗 content 与 `Linear` 完全一致，说明后面的差异不是实现 bug。
2. **全曲输入/连续 PE 有代价**：B2 比 B1 差 0.00421；16 s 预训练 encoder 没在 19,200-token 连续位置上学过，直接换 PE/输入会掉点。
3. **跨窗口收益很小**：B3−B2 只有 −0.00075（>3 min 子集 −0.00204），不足以抵消 B2 的 PE/输入损失；B3 仍比 B1 差 0.00346。
4. **曲尾覆盖不是主因**：B0 只有 −0.00056；full-chart 的负结果不是“少看了 39 张长图的尾巴”，而是表示/PE 不匹配。
5. **长图没有反转**：>3 min 和 >6.4 min 子集上 sliding 仍差于 Linear（+0.0066 / +0.0669），没有“只在长图上有效”的证据。
6. **这是冻结 probe 的下界**：fine-tune 可能修复 PE 不匹配，但跨窗口信号本身只有 0.0007–0.002，预期上限有限；花 20–50 h 的 full-chart fine-tune 不值。
7. **提前平均是第二条死路**：track-collapse 省下 12× 计算，代价是 +0.029（全塌缩）/ +0.0068（两两平均），比 PE 不匹配的代价更大。全曲方向若还要走，应保留 token、改 attention/PE，而不是塌缩。

---

## 4. 实际成本

| 阶段 | 时间 | 峰值显存 |
|---|---:|---:|
| window24（B1r，20,832 图） | 2,132 s = 35:32 | 18.7 GB |
| blockdiag（B2） | 11,137 s = 3:05:37 | 51.0 GB |
| sliding（B3） | 11,454 s = 3:10:54 | 51.0 GB |
| 三个线性头（全量 36.9M） | 2,166 s = 36:06（CPU） | — |
| B0 评分 | 10:03 | — |

总计约 **7.5 GPU-hours + 36 CPU-min**，和计划一致；但结论是负的，所以没有进入 full-chart fine-tune。

---

## 5. 决策与后续

**决策：停止 full-chart fine-tune。** 当前证据不支持 20–50 h 的投入。

**track-collapse（B4）也关闭**：G=2 已经 +0.0068，全塌缩 +0.029，且随 G 单调变差；learned pool 无法越过“单窗编码”上限，不再投入。

如果仍想追这个方向，最便宜的两个后续：

1. **先修 PE**：用 RoPE/ALiBi 替代固定正弦 PE，再做一次 frozen probe（约 2–3 h）。如果 B2 能回到 B1、且 B3 明显好于 B1，才说明“PE 是瓶颈、跨窗有效”；
2. **full-chart pretraining**（30–60 h）：在全曲滑窗上重新/继续 data2vec 预训练，再 fine-tune；这是唯一能让 encoder 真正适应 19,200-token 的路线，但 B3−B2 太小，预期收益有限。

不建议的顺序：直接 full-chart fine-tune（20–50 h）→ 发现 PE 不匹配 → 再重训。

---

## 6. 交付物

- `scripts/extract_full_chart_content.py`（window24 / blockdiag / sliding / track）
- `scripts/slurm/full_probe_extract.slurm`、`scripts/slurm/full_probe_b0.slurm`、`scripts/slurm/full_probe_smoke.slurm`
- `data/processed/chart_content_d2v_a20d_full_{window24,blockdiag,sliding}.parquet`（20,832×512）
- `results/unified/full_p4_s1/scores_fullprobe.parquet`、`metrics_fullprobe.json/csv`
- `results/unified/full_p4_s1/scores_b0.parquet`、`metrics_b0.json/csv`
- `data/processed/chart_content_d2v_a20d_{trackmean,trackmean24,trackg2}.parquet`
- `results/unified/full_p4_s1/scores_track*.parquet`、`metrics_track.json/csv`
- `scripts/slurm/full_probe_track.slurm`
- 本报告

---

## 7. 复现

~~~bash
# B0
python scripts/step2_chart_encoder.py --task rank --score-only \
  --checkpoint runs/d2v_e1_e3/h4c/a20d/train/T_conv/s1/last.pt \
  --config data2vec_main/configs/audio_style_a20_rand.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --rank-weighting pair --osu-dir data/osu_cache \
  --max-windows 0 --repeat-eval 2 --device cuda --seed 0 \
  --out-dir runs/d2v_e1_e3/h4c/a20d/1m/T_conv/s1_nocap

# 抽取（三个 mode）
python scripts/extract_full_chart_content.py \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --osu-dir data/osu_cache --max-frames 38400 --attn-mode sliding --window 384 \
  --device cuda --out data/processed/chart_content_d2v_a20d_full_sliding.parquet

# 线性头
python scripts/step2_cm3p_rank.py --in data/processed/step1_h4c_s1.parquet \
  --content-path data/processed/chart_content_d2v_a20d_full_sliding.parquet \
  --content-col embedding --model linear --lam 1e-3 --seed 0 \
  --out-signals results/unified/full_p4_s1/scores_fullprobe_sliding.parquet \
  --out-json results/unified/full_p4_s1/scores_fullprobe_sliding.json

# engine
python scripts/rank_metric_suite.py --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test \
  --scores results/unified/full_p4_s1/scores_fullprobe.parquet \
  --out results/unified/full_p4_s1/metrics_fullprobe.json \
  --out-csv results/unified/full_p4_s1/metrics_fullprobe.csv

# B4 track-collapse：array 0=trackmean(无 cap) 1=trackmean24 2=trackg2
python scripts/extract_full_chart_content.py \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --osu-dir data/osu_cache --attn-mode track --track-group 0 --max-windows 0 \
  --device cuda --strict --out data/processed/chart_content_d2v_a20d_trackmean.parquet

# 头与 engine 复用同一协议；三个臂合并成 scores_track.parquet 后跑 suite
python scripts/step2_cm3p_rank.py --in data/processed/step1_h4c_s1.parquet \
  --content-path data/processed/chart_content_d2v_a20d_trackmean.parquet \
  --content-col embedding --model linear --lam 1e-3 --seed 0 \
  --out-signals results/unified/full_p4_s1/scores_track_trackmean.parquet \
  --out-json results/unified/full_p4_s1/scores_track_trackmean.json
~~~

---

## 8. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-29 | 首版：B0–B3 结果；B1r 通过；B3 差于 Linear +0.00346，负结果；停止 full-chart fine-tune |
| 2026-11-29 | 追加 B4 track-collapse（trackmean / trackmean24 / trackg2）：负结果，+0.0290 / +0.0298 / +0.0068；确认“trunk 前平均”是死路 |
