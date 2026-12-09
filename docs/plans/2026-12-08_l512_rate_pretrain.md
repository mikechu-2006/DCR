# L512 倍速继续预训练实验计划（单臂执行版）

2026-12-08 · 本轮只跑**倍速增强臂**：在已收敛的 L512 seed-0 权重上继续训练 3 个扩展 epoch，每个 epoch 保留全部原速谱、并对四种倍速各采样半份。按现有谱面时间戳、且**不重算裁剪**的口径，增强臂共 **813,239,866 个有效 token、111,677 段**，主计算约 **0.2061 EFLOP**（按旧 L512 同吞吐约 **2.9 GPU-h**）。起点为 ep10，起点参照用同一 checkpoint 新做原速读出。

## 0. 本轮范围与对照结构

| 实验臂 | 输入 | 本轮状态 |
|---|---|---|
| 倍速增强 `rate_mix` | 1.0× 加 0.9×、0.95×、1.05×、1.1× | **执行** |
| 起点参照 `start` | ep10 权重，原速清单，只抽取不训练 | **执行**（新读出） |
| 原速重放 `replay` | 增强臂同一批原速抽样与顺序，全部以 1.0× 输入 | **暂不跑**（见下） |

主比较从初版的「增强 − 重放」改为 **增强 − 起点**。依据：预训练已收敛、走完日程（L512 s0 val 在 ep9→ep10 为 0.013409→0.013423、收尾 LR 1e-6，见[结果 §19](../s512l_attention_radius_results.md)），用同分布数据继续训练不再有收益，因此增强臂相对起点的差可以归给倍速增强。代价是：若变速样本只起到「多训 813M token」的等效作用，本轮的差值会偏高，需在结论里写明。重放臂保留为可选补跑——同一份清单把 `rate_pct` 全置 100 即可（约 0.206 EFLOP / 2.9 GPU-h），需要更强对照时恢复原始主比较。

## 1. 起点与起点参照

- 起点：`epoch09.pt`（ep10、step 31,025、累计 900,532,140 有效 token），HPC `aiaa3111_l01_008` 家目录，`sha256 7595fd7867cb92c5f253177b1cb53568aee7f4af7c8d2ea734c69cac35195355`，已拷到 A6000 `results/l512_rate_pretrain/start/epoch09.pt`（落地后 sha256 一致）。初版准备的 ep08 降级分支**不再使用**。
- 起点参照：同一 checkpoint 用原速清单抽整谱表示，走与增强臂相同的 B 协议（10 个 MLP seed、sched10 / val-best、逐谱等权集成、val 拟合 β），本轮新做。ep08 的 0.540711 只作方法自洽性参照，不作为本轮验收数。
- 模型：宽 512、8 层、8 头、ff_mult 4，前四层 ±128、后四层 ±512，32 global token，[L512 配置](2026-12-05_s512l_attention_radius.md#模型与固定条件)。

## 2. 采样与时间变换

原始语料为清单中 `pretrain_split=fit` 的 **12,300 张谱、12,409 段**（[原速段清单](../../data/processed/full_chart_segments.parquet)，sha256 `f1db4eb0…b8602`）。每个扩展 epoch 使用 12,300 张原速谱，四种非 1.0× 倍速各无放回采样 6,150 张，合计 **36,900 次谱面输入**；选中一张谱后使用该倍速下的全部谱段。

- 排列：`np.random.SeedSequence([20261208, rate_pct, (epoch - 1) // 2])`，倍速之间独立；第 1、2 个扩展 epoch 取同一排列的前半、后半（两轮合起来覆盖全部 12,300 张），第 3 个扩展 epoch 取新排列的前半。
- 时间变换：`at_rate`（与 MMA Reform 部署的 CPU 服务逐字节一致，本轮复制为 [`dcr/rate_transform.py`](../../dcr/rate_transform.py) 以便在 python 3.10 上运行）——note 起点、LN 终点、TimingPoints 偏移与红线 beat length 除以倍速、整数毫秒舍入；继承线 SV 参数、hitsound/音量原样保留。
- **裁剪不重算**（本轮决定）：段边界取原清单 `start_frame`/`end_frame` 除以倍速后取整，不重跑 5 s 分箱/15 s 平滑裁剪与 420 s 等分。于是同一张谱在五种倍速下 `segment_idx` 与 `n_segments` 完全一致，重放臂可与增强臂逐段配对；420 s 上限自动成立。
- 容量：0.9× 的最长段为 21,000/0.9 = **23,334 token**，超过旧位置表 23,000，训练改用 `max_frames=24000`（正弦 PE 是 `persistent=False` 的 buffer，`--init-ckpt` 严格加载不受影响）。
- 截断：个别段缩放后 `end_frame` 比变速谱自身 `n_frames` 多 1 帧，数据集按 `n_frames` 截断，代价恰好 1 token（`verify.json` 统计）。1.0× 直接读原谱与原清单，逐元素复现历史路径。
- 训练缓存按 `(beatmap_id, rate_pct)` 区分：1.0× 用 `data/osu_cache`，其余读 `data/osu_rate/<rate_pct>/<beatmap_id>.osu`（预生成）。EMA teacher 与 student 用同一版输入，student 再做 span mask；倍速变体只用于自监督训练。

## 3. Token 与算力预算（不重算裁剪口径）

| 扩展 epoch | 1.0× | 0.9× | 0.95× | 1.05× | 1.1× | 增强臂合计 | 段数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 90,053,214 | 50,051,725 | 47,007,117 | 42,676,011 | 41,045,901 | 270,833,968 | 37,230 |
| 2 | 90,053,214 | 50,006,799 | 47,786,029 | 43,089,418 | 40,821,188 | 271,756,648 | 37,224 |
| 3 | 90,053,214 | 49,814,637 | 46,996,764 | 42,995,732 | 40,788,903 | 270,649,250 | 37,223 |
| 合计 | 270,159,642 | 149,873,161 | 141,789,910 | 128,761,161 | 122,655,992 | **813,239,866** | **111,677** |

与初版（重算裁剪）的 813,629,820 / 111,780 段差 0.05%，来源就是「段边界按比例缩放」带来的每段 ≤1 token 取整差。单轮初算因子仍是 1 + 0.5(1/0.90 + 1/0.95 + 1/1.05 + 1/1.10) = 3.0126。

| 工作 | FLOP 估算 | 按旧 L512 同吞吐折算的 GPU 卡时 |
|---|---:|---:|
| 倍速增强训练 813,239,866 token | **0.2061 EFLOP** | **约 2.89 GPU-h** |
| 起点抽取、增强臂抽取（各一遍原速 train/val/test） | 每遍约 0.00743 EFLOP | 另测 |
| 读出（10 seed B，2 份表示） | — | 另测 |

卡时原按旧 L512 在 11,550.9 秒内处理 9.005 亿 token 推算（77,960 token/s）。A6000 实测（同一张卡、bf16、batch 2）：46,668 token 稳态 **0.79 s/步（59.2k token/s）**，14,000 token **0.34 s/步（41.8k token/s）**，峰值显存 11.3 GiB；拟合约 0.15 s/步固定开销 + 1.4e-5 s/token，实际段长混合预计 **0.4 s/步量级**、三轮约 **3.3–4 h**（验证与存盘另计）。增强臂结束时累计曝光约 **1,710,397,662 token**。优化步数：每更新 4 段，三轮 9,308 / 9,306 / 9,306，合计 **27,920** 步。

## 4. 训练配方（本轮确定）

| 项 | 取值 | 说明 |
|---|---|---|
| 初始权重 | `epoch09.pt` | student 与 teacher 都来自该 checkpoint；AdamW 重建；EMA master 从 teacher 参数初始化 |
| 优化 | AdamW，wd 0.01，β (0.9, 0.98)，grad clip 1.0 | 与历史一致 |
| 学习率 | 峰值 **3e-5**，前 **5%** warmup（约 1,396 步），cosine 到 3e-7 | 新阶段从 step 0 计，horizon = 27,920 步；起点收尾 LR 是 1e-6，这里热重启 |
| EMA | **常数 0.9999** | 起点 teacher 已是 0.9999 的平滑副本；若按默认从 0.999 退火，前 1 万步 teacher 会追着 student 走 |
| 批与精度 | batch 2 × grad-accum 2（4 段/更新），BF16，dropout 0.1 | 与历史一致 |
| 自监督 | mask_prob 0.065、mask_length 10、teacher top-k 6 | 与历史一致 |
| 轮数 | **固定 3 轮跑完**（`--no-early-stop`），每轮存 `epochNN.pt`，另存 `last.pt`/`best.pt` | 每轮用原速固定 mask 的 SSL val |
| 断点续跑 | 只在 **epoch 边界**恢复（model/opt/ema/step/epoch），epoch 内进度不存 | 单轮约 1 小时，重启代价 ≤ 1 轮 |
| 打乱 | 每 epoch 重建 DataLoader，`generator.seed = seed*1000 + epoch + 1` | 重放臂将来用同一清单（`rate_pct` 全 100）会得到逐批相同的顺序 |
| 资源 | A6000 48 GB，`num-workers 3`，per-rate 缓存 FIFO 上限 1,024 谱（约 70 KB/谱），`max-hours 24` | 机器 31 GB 内存、与他人共享 |

## 5. 实施与验收

已落地并本地验证：

1. [`scripts/build_rate_manifest.py`](../../scripts/build_rate_manifest.py) — 抽样、按比例缩放段边界，写 `data/processed/full_chart_rate_segments.parquet`（字段 `epoch, occurrence, beatmap_id, split, pretrain_split, planned_rate_pct, rate_pct, segment_idx, n_segments, start_frame, end_frame, n_frames_orig, n_tokens, n_tokens_orig`）与同名 `.summary.json`；`--mode replay` 可生成配对的重放清单。
2. [`scripts/materialize_rate_osu.py`](../../scripts/materialize_rate_osu.py) — 用 `at_rate` 生成 `data/osu_rate/<rate_pct>/<beatmap_id>.osu`，同进程重新解析并与计划段帧比对，写 `verify.json`（失败数、被截断行数、按倍速的 token 损失）。
3. [`scripts/check_rate_pipeline.py`](../../scripts/check_rate_pipeline.py) — CPU 验收：1.0× 逐元素复现历史张量与 token 数；rated 行 token 与计划一致（允许 1 token 截断）；最长段不超过容量。
4. [`scripts/check_rate_transform.py`](../../scripts/check_rate_transform.py) — 逐字节比对 `dcr.rate_transform.at_rate` 与部署服务（20 张谱 × 4 倍速 = 80 次比对，0 不符）。
5. [`scripts/pretrain_full_chart_radius.py`](../../scripts/pretrain_full_chart_radius.py) — 数据入口扩展：识别带 `epoch` 的清单（每 epoch 一个数据集/loader，val 固定取原速清单）、按 `rate_pct` 选缓存、`--max-frames`/`--rate-osu-dir`/`--cache-entries`/`--limit-ids`；无 `epoch` 列时保持原行为。`scripts/step2_chart_encoder.ChartCache` 增加可选 FIFO 上限（默认 0 = 不限）。
6. [`scripts/run_rate_pretrain.sh`](../../scripts/run_rate_pretrain.sh) — A6000 五阶段：`plan | materialize | check | smoke | train`，训练阶段先写 `provenance.sha256`（ckpt、清单、代码）。

验收状态：

- 已通过（本地 CPU）：1.0× 逐元素一致 PASS；23,334 token 最长段可构建；rated 行 token 数与清单一致（仅 1 token 截断）；变换实现与部署服务逐字节一致；清单在 A6000 上重建后数值列逐列一致。
- 已通过（A6000）：`epoch09.pt` 落地 sha256 与源一致；`data/osu_rate/` 全量材料化 **49,200 个文件、0 失败、2.5 GB**；同一套 CPU 验收在 A6000 上重跑 PASS（8 张短谱与 4 张最长谱，1.0× 逐元素一致，最长 23,334 token）。`verify.json` 显示 74,450 条变速行中 **7,791 条（10.5%）** 的缩放末帧比变速谱多 1 帧、被数据集截断，token 损失 ≤ 7,791（相对 8.13 亿 < 0.001%），实际值以训练日志的 `tokens_seen` 为准。
- 已通过（A6000）：`epoch09.pt` 严格加载（epoch=9、step=31,025、209 张量、26.5M 可训练参数），23,334 token × batch 2 前向+反向跑通，峰值显存 11.3 GiB。
- 待通过（A6000 GPU smoke）：短谱 8 步 + 最长段 4 步的前向/反向，记录 s/step、显存峰值、实际 mask 比例，把 2.89 GPU-h 的假设换成实测值；四类样本覆盖纯 tap、LN、带继承节奏线、跨 420 s 边界的变速谱。
- 正式运行记录：实际更新数、有效/padding token、mask 比例、学习率曲线、吞吐、源 checkpoint sha256、清单 sha256、`verify.json`。

## 6. 下游评测与判定

- 抽取：`start`（ep10）与 `rate_mix`（扩展 ep03）各用**原速清单**抽整谱表示，同一 `--batch-size/--num-workers/--device`。
- 读出：同一 10 个 B MLP seed、`sched10 / val-best`、逐谱等权集成、val 拟合 β，固定 `fixed180_a995` 的谱与 pairs（[当前 B 协议 §20](../s512l_attention_radius_results.md)）。
- 报告：test record NLL、逐头配对差、玩家聚类 2,000 次的配对 95% CI。本轮比较是 **rate_mix − start**。
- 判定：Δ ≤ −0.002 且配对区间上界 < 0 → 增强有收益，再考虑补跑重放臂或接既定 BT 微调；区间完全落在 ±0.002 内 → 视为实用等效；区间仍允许 ≥0.002 的收益 → 保留不确定性。SSL val loss 只作训练诊断，决策以冻结 B 的原速排序为准。

```bash
RUN=results/l512_rate_pretrain
python scripts/extract_full_chart_embed.py \
  --ckpt "$RUN/start/epoch09.pt" --upper-window 512 \
  --manifest data/processed/full_chart_segments.parquet \
  --out-dir "$RUN/emb/start/ep10" --device cuda
python scripts/extract_full_chart_embed.py \
  --ckpt "$RUN/rate_mix/checkpoints/epoch02.pt" --upper-window 512 \
  --manifest data/processed/full_chart_segments.parquet \
  --out-dir "$RUN/emb/rate_mix/ep03" --device cuda

python scripts/fit_radius_readout_matrix.py \
  --emb-root "$RUN/emb" --radii start,rate_mix --epochs ep10,ep03 \
  --out-dir "$RUN/readout" --arms B --seeds 0,1,2,3,4,5,6,7,8,9 \
  --epochs-readout 10 --sched-epochs 10 --patience 99 \
  --max-pairs 2000000 --device cuda

python scripts/paired_bootstrap_scores.py \
  --score "start=$RUN/readout/start/ep10/B/ensemble/scores_val.parquet,$RUN/readout/start/ep10/B/ensemble/scores_test.parquet" \
  --score "rate_mix=$RUN/readout/rate_mix/ep03/B/ensemble/scores_val.parquet,$RUN/readout/rate_mix/ep03/B/ensemble/scores_test.parquet" \
  --ref start --reps 2000 --out "$RUN/paired_rate_mix.json"
```

## 7. 已知偏离与遗留不确定性

1. **BPM 通道随倍速改变。** 20 通道含 tempo 组（`bpm = log2 局部 BPM`），红线 beat length 除以倍速后该通道随之变化，模型可以借它识别倍速。这与游戏内 DT/HT 的真实显示一致，本轮保留；若要严格的「不可识别倍速」不变性，需要固定 tempo 组，未采用。
2. **整毫秒舍入**：变速用与部署同一实现（`at_rate`）而非浮点精确缩放；100 Hz 下偶有 1 帧位移，与 §3 的 token 统计口径一致。
3. **混批 padding**：1.0× 长段与 1.1× 短段同批会 padding，正式运行记录 padding token。
4. **单 seed、无重放臂**：结论只能支持「增强 vs 起点」这一层，不能把「额外训练」从「倍速」里完全剥离。
5. 若之后补跑重放臂，用 `build_rate_manifest.py --mode replay` 生成同顺序清单即可，其余命令不变（只换 `--manifest` 与 `--out-dir`）。

## 8. 实际运行与结果（2026-12-09）

### 8.1 训练（实测）

| 项 | 实测 | 计划 |
|---|---|---|
| 优化步数 | **27,919** | 27,920 |
| 有效 token | **813,236,680** | 813,239,866（差 −3,186 = 逐段 ≤1 token 截断） |
| padding token | 232,363,320（有效占比 **77.78%**） | 未预估 |
| GPU 训练时间 | **9,664.5 s ≈ 2.68 h**（3 轮合计，不含重启） | 估算 2.89 GPU-h |
| 结束 LR | 3.0e-7（cosine 走完，min_ratio 0.01） | 3e-7 |
| SSL val（原速固定 mask） | 0.013632 → **0.013535** → 0.013928 | 诊断用 |
| best epoch | plan_epoch 2（step ~18,600） | — |

运行环境与中断记录：A6000（RTX A6000 48 GB，与他人共享）。期间发生 **3 次内存保护暂停**（`MemAvailable` 触底，主动存盘退出）与 **2 次 OOM 被杀**，全部从 `partial.pt` 续跑，单次损失 ≤250 步（约 4 分钟）；检查点后来改为原子写（`.tmp` + `os.replace`），权重搬到 `/data/disk1/scratch/wchu663/rate_ckpt`（disk2 剩 2 GB，disk1 剩 150 GB）。吞吐在 20–51k token/s 之间随主机负载波动，空载时 50.8k。

产物：`results/l512_rate_pretrain/rate_mix/{checkpoints/epoch00.pt,epoch01.pt,epoch02.pt,best.pt,config.json,metrics.jsonl,summary.json,status.json}`。

### 8.2 读出（10 seed B，sched10 / val-best，β 在 val ensemble 上拟合）

| 臂 | val record | test record | β |
|---|---:|---:|---:|
| `start`（ep10） | 0.560376 | **0.540536** | 0.8121 |
| `rate_mix`（扩展 ep03） | 0.557366 | **0.540290** | 0.8246 |

配对 bootstrap（玩家聚类，2,000 次重采样，`--ref start`）：

| 指标 | 逐谱均值差 | 95% CI |
|---|---:|---|
| test **record** NLL | **−0.000251** | [−0.000802, +0.000280] |
| test pair NLL | **−0.000844** | [−0.001426, −0.000242] |

逐头（10 个 MLP seed）配对差：均值 **−0.000189**、SD **0.003052**、**5/10** 为负；单头均值 start 0.543940 / rate_mix 0.543752。

### 8.3 判定

按 §6 的预注册规则：record 差的 95% CI 完全落在 ±0.002 内 → 本轮判为 **实用等效**，倍速增强没有带来可测量的原速排序收益。pair NLL 有一个极小但可检出的改善（−0.00084，CI 不含 0），量级不足 0.001，不支持「排序收益」的主张。

外部参照让这个结论更清楚：同协议（10 seed B / sched10 / val-best）下 ep08 = 0.540711、ep10 = 0.540536，即**两个普通原速 epoch 只值 −0.000175**；本轮倍速增强拿到 −0.000251，同量级。也就是说「多训 813M token 的变速数据」与「再训 2 个普通 epoch」不可区分。

因此：**不补跑重放臂、不接既定 BT 微调**。若要继续这条线，需要先回答「效应被稀释在 2 万张谱上，还是本任务对 ±10% 时间缩放本就不敏感」——前者要更大规模/更强倍速（如 ±20%），后者要换任务（例如直接评测倍速输入的排序）。

### 8.4 复现

```bash
RUN=results/l512_rate_pretrain
python scripts/extract_full_chart_embed.py --ckpt "$RUN/start/epoch09.pt" --upper-window 512 \
  --manifest data/processed/full_chart_segments.parquet \
  --out-dir "$RUN/emb/start/ep00" --device cuda --batch-size 4 --num-workers 3
python scripts/extract_full_chart_embed.py --ckpt "$RUN/rate_mix/checkpoints/epoch02.pt" --upper-window 512 \
  --manifest data/processed/full_chart_segments.parquet \
  --out-dir "$RUN/emb/rate_mix/ep00" --device cuda --batch-size 4 --num-workers 3
python scripts/fit_radius_readout_matrix.py --emb-root "$RUN/emb" \
  --radii start,rate_mix --epochs ep00 --out-dir "$RUN/readout" --arms B \
  --seeds 0,1,2,3,4,5,6,7,8,9 --epochs-readout 10 --sched-epochs 10 \
  --patience 99 --max-pairs 2000000 --device cpu --threads 10
python scripts/paired_bootstrap_scores.py \
  --score "start=$RUN/readout/start/ep00/B/ensemble/scores_val.parquet,$RUN/readout/start/ep00/B/ensemble/scores_test.parquet" \
  --score "rate_mix=$RUN/readout/rate_mix/ep00/B/ensemble/scores_val.parquet,$RUN/readout/rate_mix/ep00/B/ensemble/scores_test.parquet" \
  --ref start --reps 2000 --out "$RUN/paired_rate_mix.json"
```
