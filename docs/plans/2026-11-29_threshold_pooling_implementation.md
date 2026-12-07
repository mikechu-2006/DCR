# 达标聚合（per-token）实现计划

**日期** 2026-11-29。**状态** 实现计划，准备开始。

> 设计：[2026-11-29_accuracy_threshold_pooling.md](2026-11-29_accuracy_threshold_pooling.md)（per-token 版）。
> 前置计划：[2026-11-29_threshold_pooling_finetune_plan.md](2026-11-29_threshold_pooling_finetune_plan.md)（窗口级版本；本文件把它改成逐 token 的可执行版本）。
> 协议：rank-v1（[docs/rank_protocol.md](../rank_protocol.md)），H4c full P4 s1（`step1_h4c_s1.parquet`）。

---

## 0. 范围与不可变口径

- **读出**：16 秒非重叠窗；a20d 最后一层 token 状态（50 Hz，最多 800 个/窗）；共享线性头 `d_i = w^T h_i`，`b=0`（整谱平移在 BT 分差里抵消）。
- **判定对齐**：一个 tap 记一次；**LN 的头、尾各记一次**（可能落在不同窗）；100 Hz 帧索引整数除以 2 转 50 Hz token；半开区间 `[s, s+W)`；多个对象落在同一 token 时共用 `d_i`，`p_i` 记为对象数。
- **聚合**：固定共享斜率 `c=1`；预算用**扫描参数 `δ`** 表示：`Σ p_i(d_i−x)_+ = δ P`，`P=Σp_i`（全谱，不因删段而改）。`ε` 只属于双头设计，本轮固定斜率不用 `ε`。
- **训练**：只保留 `n_frames <= 38400` 的谱；每批 4 个玩家段、各至多 6 张谱（≤24 张唯一谱）；每张谱用全部 16 秒窗；300k pair views 起。
- **评测**：val/test 覆盖整谱；超过 384 秒的谱按连续 384 秒块（≤24 个窗）切虚拟谱，每块单独求 `x_c`，原谱标量取 `Σ P_c x_c / Σ P_c`。
- **Stage A（本轮做）**：对全部计分窗跑**全量前向**，但只缓存 `p_i>0` 的 token 状态；线性头用 active-set 迭代拟合。
- **Stage B/C（后续，本轮不跑）**：TP（threshold）vs TPm（notemean）微调、rank-v1 评测；本轮只到 Stage A。

---

## 1. 数据与存储（核心）

### 1.1 全量前向范围

逐 token 后，旧的 24 窗均值缓存不能用于 Stage A；必须对每张谱的**每个** 16 秒窗做一次前向，取均值前的 token 状态。范围：

| split | 图 | 16 秒窗 | 说明 |
|---|---:|---:|---|
| train（≤384s） | 13,358 | 127,794 | 217 张 >384s 图已排除 |
| val | 1,534 | 15,327 | 含 25 张长图的 250 个尾窗 |
| test | 1,362 | 16,127 | 含 39 张长图的 398 个尾窗 |
| **合计** | **16,254** | **159,248** | |

### 1.2 存哪、存多少

全 token 与只存 `p_i>0` 的对比（512 维；fp16/bf16 每 token 1 KB；fp32 2 KB）：

| split | 全 token | 全 fp16 | 全 fp32 | `p_i>0` 位置 | **实际 h** | p_mass |
|---|---:|---:|---:|---:|---:|---:|
| train | 96.97M | 99.3 GB | 198.6 GB | 13.42M | **13.7 GB** | 18.50M |
| val | 11.65M | 11.9 GB | 23.9 GB | 1.64M | **1.7 GB** | 2.24M |
| test | 12.33M | 12.6 GB | 25.3 GB | 2.38M | **2.4 GB** | 3.38M |
| **合计** | **120.95M** | **123.8 GB** | **247.6 GB** | **17.43M** | **17.9 GB** | **24.12M** |

结论：

- **只存 `p_i>0` 是精确的，不是近似**：`p_i=0` 的 token 在阈值方程和 BT loss 里权重为 0；它们的上下文已经通过共享 encoder 的注意力进入 `p_i>0` 的 `h_i`，前向必须算，但**不必存**。
- 位置数 = tap 数 + 2×LN 数；LN 头/尾各 0.5，合计 1，所以 **P 仍是对象数 24.12M**，但 0.5 权重落在两个位置上。实测（2026-11-30）**positions/object ≈ 0.72**（13.42M / 18.50M）：同一 20 ms token 上的多个判定会合并，296 张图抽样的 1.208 是无碰撞的高估。
- 实测 `h.bin` 合计 **17.9 GB**（train 13.7 + val 1.7 + test 2.4），index 另 ~0.1 GB；HPC 的 172 T 空闲和 503 GB 内存都放得下；本地 6 GB 空闲**放不下**，Stage A 必须在 HPC CPU 上跑。
- 之前的 29.8 GB 是无碰撞估计；2× 对象数的 49.4 GB 仍是安全上界，但实测小很多。全 token 的 123.8 GB 不存。

### 1.3 缓存格式（建议）

- 目录：`data/processed/h4c_a20d_token_states/`。
- 每个 split 一份：`train.parquet` / `val.parquet` / `test.parquet`，列：
  `beatmap_id:int64, window_idx:int16, token_idx:int16, p_i:int16, h:fixed_size_list<float16,512>`。
- 另加 `manifest.json`：ckpt sha256、config、`max_windows=0`、dtype、每 split 的图/窗/token 数、git_rev。
- 若 parquet 的 24M 行读放大明显，可改为 `h.npy`（fp16，mmap）+ `index.parquet`（上面的索引列 + 行偏移）；Stage A 一次载入或 mmap，按 chunk 转 fp32 做 `H@w`。

### 1.4 提取的 QA

- 每张谱 `Σ_{tokens} p_i = n_notes_total`（tap 1；LN 头 0.5 + 尾 0.5，合计 1）。
- 每个窗的 `Σ p_i` = 该窗 tap 的 onset 数 + 落在该窗的 LN 头/尾 0.5；块 0 的 onset 部分与旧 `h4c_a20d_window_notes.parquet` 一致，LN 尾额外加到尾窗；总数用事件表核对。
- `window_idx` 覆盖 `0..ceil(n_frames/1600)-1`，尾窗存在；`token_idx` 在 `valid_out` 内；`h` 全部 finite（沿用 `nan_to_num` 保护）。
- 旧 24 窗均值缓存只作为窗口级历史对照，不参与逐 token 拟合。

---

## 2. 工件清单

| 文件 | 作用 |
|---|---|
| `dcr/threshold_pool.py` | 算子本体：dense `(C,K)` + ragged/segment 版本；诊断版 |
| `scripts/extract_token_states.py` | **新增**：全量前向，只写 `p_i>0` token |
| `scripts/probe_threshold_pool.py` | Stage A：noteweight 初始化 + active-set 凸迭代 + 精确目标验收 + L-BFGS polish |
| `scripts/step2_threshold_pool.py` | Stage B：逐 token 头、TP/TPm 微调、score-only |
| `scripts/test_threshold_pool.py` | 单测（算子、对齐、梯度、恢复） |
| `scripts/slurm/h4c_threshold.slurm` | HPC 提交（提取 + 训练 + 评分） |
| `scripts/add_threshold_scores.py` | 并表 TP/TPm 到 `scores.parquet` |
| `data/processed/h4c_a20d_token_states/*` | 稀疏 token 缓存 |
| `results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/*` | `w_*.npy`、`d_*_test.parquet`、`pool_ablation.json`、`iterations.jsonl` |
| `runs/.../train/{TP,TPm}/s1/*` | checkpoint、300k 快照、diag |
| `results/unified/full_p4_s1/*` | scores、metrics、结果文档 |

---

## 3. 实现顺序

### M0 算子 + 单测（CPU，无数据依赖）

- `dcr/threshold_pool.py`：
  - `threshold_pool(d, p, valid, delta, c=None)`：`(C,K)` dense，返回 `x (C,)`、`active (C,K)`、`diag`。
  - `threshold_pool_segments(d, p, ptr, delta, c=None)`：ragged，`ptr` 为每张谱的 token 偏移；Stage A 用。
  - 全程 FP32；`torch.sort(stable=True)`；`cumsum`；`max(W,eps)`；`P=0` 置 invalid。
- 单测覆盖前置计划的 15 条 + 新增：
  - 固定 active set 时 `x` 与 affine 公式逐位一致；
  - 先线性读出后 gather vs 先 gather 后线性读出一致；
  - `p_i` 加权与复制 `p_i` 次一致；
  - 分块长谱的 `ΣP_c x_c/ΣP_c` 与逐块手算一致；
  - 分段续训/恢复。
- 验收：G0 全绿，再动数据。

### M1 全量前向提取（HPC GPU / CPU）

- `scripts/extract_token_states.py`：
  - 加载冻结 a20d；对 train（≤384s）、val、test 的每个窗 `window_starts(...)` 全量前向；`out` 取 `nan_to_num` 后的 token 状态。
  - tap 记 onset 1.0；LN 记头 0.5、尾 0.5（可能不同窗）；映射到 `(window_idx, token_idx)`；gather `p_i>0` token；写 fp16。
  - 分块写，内存只保留一个 batch 的 `out`；不保存 `p_i=0` token。
- 成本：159,248 个窗；A800 约 30–60 min 量级（按 `precompute_window_vectors` 的吞吐外推，需实测）；CPU 数小时。输出约 25 GB。
- 验收：§1.4 的 QA 全过；随机抽 20 张图与旧窗口均值缓存/窗口计数对拍。

### M2 Stage A：active-set 线性头（HPC CPU）

`scripts/probe_threshold_pool.py`，输入 `--token-cache`、`--split-table`、`--deltas`、`--lam`、`--fit-pairs`：

1. **noteweight 初始化**：图级特征 `a_c = Σ p_i h_i / P_c`；拟合 BT（logistic + λ），凸；得到 `w0`。这是 `A_c=全部 token` 的特例。
2. **active-set 迭代**（每轮）：
   - 用**精确闭式解**算 `d = H w`、`x_c`、`A_c={p_i>0, d_i>x_c}`（不用固定-A 公式更新）；
   - 固定 `A_c`，图级特征 `a_c=Σ_{A_c} p_i h_i/P_{A_c}`、偏移 `b_c=-δP_c/P_{A_c}`；
   - 解凸的 logistic：`u = (a_b-a_a)·w + (b_b-b_a)`；
   - 用**精确** `x` 算 BT loss；只在新 loss 更低时接受，否则阻尼/回溯；
   - 直到 `A` 稳定或 max 轮数。
3. **polish**：从最好 `w` 出发，对精确目标跑几十步 L-BFGS（解析次梯度）。
4. **选择**：val 上拟合 β、算 val pair NLL；`δ` 网格 `0.01,0.02,0.035,0.05,0.1,0.2,1.0`（窗口级起点，逐 token 重测），`λ=1e-3/1e-2`；val 选最佳；test 只评一次。
5. **对照**：同 token 缓存/同 pair/同 λ 的 `noteweight`；旧窗口级 `max/meanl2` 只作历史。
6. **输出**：`w_*.npy`、`d_*_test.parquet`、`pool_ablation.json`、`iterations.jsonl`（每轮 active token/note 占比、|w|、exact loss、A 变化量）。

长谱：按 24 窗块求 `x_c`，`P_c` 加权；`noteweight` 对分块不变，TP 会变，需在 `scorer` 里统一。

### M3 Stage B：微调（HPC A800，后续；本轮不跑）

`scripts/step2_threshold_pool.py`：

- 复用 `ChartCache`、`pair_targets`、`sample_rows`、`val_nll`、`snapshot_state/atomic_torch_save`、导出布局。
- 参数：`--aggregator threshold|notemean|framemean`、`--local-head linear|mlp`、`--budget-delta`（默认取 Stage A val 值，首轮 `ε=0.035`）、`--init-local`、`--window-notes`（只做 QA）、`--max-windows 0`（eval；train 由 384s 过滤保证 ≤24）、`--diag-every`。
- 每批 4 玩家 × ≤6 图；每图全部 16 秒窗；逐 token 头只 gather `p_i>0` 的 token 进算子；TP 每谱一个 `x`，TPm 为 `Σp_i d_i/Σp_i`。
- 显存：首轮用 `torch.utils.checkpoint`（精确复现 dropout）或 dropout=0 跑短跑；实测活跃窗比例、峰值显存、pair views/s；只有确认两遍反传能省才做。
- 300k 快照必须可续训：修 `save_ckpt`（snapshot 也存 optimizer）+ 保存 numpy/torch RNG + `snapshot_at`；或在新脚本内实现等价逻辑。
- score-only：一次前向导出逐 token `d_i,p_i`（val/test），离线扫 δ，写选定 δ 的 `d_val/d_test` 和 `score_metrics.json`。

### M4 Stage C：评测（本地 CPU，后续；本轮不跑）

- `add_threshold_scores.py` 并表 TP/TPm（不改主表已有列）。
- `rank_metric_suite.py --calib-split val --test-split test`：pair/record/macro NLL + β + lw Spearman。
- `rank_paired_delta.py`：TP vs TPm、TP vs C、TP vs D，玩家簇 + 图簇 bootstrap。
- 子组：<60s / ≥180s / >384s / 稀疏窗；C/D 用同一分块规则重评分（或标注覆盖差异）。
- 诊断：active token/窗/判定占比、全活跃图比例、每步零梯度 token 占比、β 漂移、|w| 轨迹。

---

## 4. 判据

| 门 | 条件 | 动作 |
|---|---|---|
| G0 算子 | 单测全绿；固定 A 的 affine 一致；ragged/dense 一致；恢复一致 | 不过不进 M1 |
| G0b 存储 | `Σp_i` 逐谱等于对象数；块 0 与旧计数逐窗一致；尾窗齐全；缓存 ≤30 GB | 不过不进 M2 |
| G1 Stage A | val 选 ε/λ；与 `noteweight` 的配对 Δ；active 占比与 ‖w‖ 轨迹合理；exact loss 不震荡 | 异常先查实现/尺度 |
| G2 Stage B | 300k val 上 TP vs TPm 的配对 NLL 差 + 学习曲线；目标 ≥0.002 | 决定是否续 1M |
| G3 外部 | TP vs C（0.57233）好 ≥0.002 且 lw 不低 | 主结论；注意 C/D 覆盖 |
| G4 诊断 | active 占比、全活跃图、β、bad batch、吞吐 | 检查是否塌到极少 token 或接近全活跃 |

---

## 5. 命令（预演）

```bash
# M1 提取（HPC；示例）
python scripts/extract_token_states.py \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --config data2vec_main/configs/audio_style_a20_b.yaml \
  --split-table data/processed/step1_h4c_s1.parquet \
  --splits train,val,test --out-dir data/processed/h4c_a20d_token_states \
  --dtype fp16 --max-windows 0 --device cuda

# M2 Stage A（HPC CPU）
python scripts/probe_threshold_pool.py \
  --token-cache data/processed/h4c_a20d_token_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --eps 0.035 --lam 1e-3 --fit-pairs 4001284 --seed 0 \
  --out-dir results/d2v_e1_e3/h4c/a20d/threshold_probe/s1

# M3 Stage B（HPC）
sbatch --export=ALL,ARM=TP,SEED=1,PAIR_VIEWS=300000 scripts/slurm/h4c_threshold.slurm
sbatch --export=ALL,ARM=TPm,SEED=1,PAIR_VIEWS=300000 scripts/slurm/h4c_threshold.slurm

# M4 评测（本地）
python scripts/add_threshold_scores.py --budget 300k --runs runs/d2v_e1_e3/h4c/a20d \
  --out results/unified/full_p4_s1/scores.parquet
python scripts/rank_metric_suite.py --split-table data/processed/step1_h4c_s1.parquet \
  --calib-split val --test-split test --scores results/unified/full_p4_s1/scores.parquet \
  --out results/unified/full_p4_s1/metrics.json --out-csv results/unified/full_p4_s1/metrics.csv
```

---

## 6. 已确认与剩余

已确认：**δ 扫描**（不再有 ε 旋钮）；**LN 头/尾各 0.5**；**原始 post-norm token 特征**，不做 L2/z-score；Stage A 用 dense + segments + 解析梯度；**本轮只做 M0–M2**，Stage B/C 推迟；提取走 HPC `sbatch`（登录 shell 有 `/opt/slurm/bin/sbatch`；登录节点本身无 GPU，GPU 在 `i64m1tga800ue` / `debug` / `emergency_gpu`）。

剩余：

1. **落盘位置/格式**：`data/processed/h4c_a20d_token_states/{train,val,test}/{h.bin,index.parquet,manifest.json}`，fp16；约 30 GB。确认盘空间和这个布局。
2. **δ 网格**：`0.01,0.02,0.035,0.05,0.1,0.2,1.0` × λ `1e-3/1e-2`；首轮够不够？
3. **Stage A 提交队列**：HPC CPU 队列（`i64m512u` 等）是否要排队；若排队长，按你说的 debug/本地。Stage A 是小时级 CPU；确认用哪个队列。
4. **C/D 重评分**：Stage C 再做；本轮不涉及。

---

## 7. 风险

1. **尺度不可识别**：δ 与 λ 耦合；active 比例会随 `‖w‖` 漂；每轮记录 `‖w‖`/active 占比；必要时固定特征尺度或在 val 上选 δ。
2. **active-set 迭代不单调**：固定 A 是真实 `x` 的下界，凸步可能让精确 loss 变差；必须用精确 loss 验收 + 最终 L-BFGS polish；与"从 0 直接 L-BFGS"对照。
3. **存储/IO**：29.8 GB fp16 可存（上界 49.4 GB）；`h.bin` + index 按 chunk 读；Stage A 的 `H@w` 按 chunk 做，避免一次性 60 GB fp32。
4. **提取**：159k 窗全量前向；HPC GPU 30–60 min 量级；CPU 数小时；先抽 50 张图 smoke 再全量。
5. **两遍反传/dropout**：逐 token 的 active 窗可能接近全窗，两遍不省；先用 checkpointing 或 dropout=0 跑短跑。
6. **续训**：现有 `save_ckpt`/resume 不满足计划；不修就无法从 300k 续到 1M。
7. **C/D 覆盖**：TP/TPm 用分块全谱，C/D 是 24 窗；不重评分则 G3 只能作描述性对照。

---

## 8. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-29 | 首版：逐 token 口径、全量前向 + 只存 p>0 的存储表、active-set 拟合、M0–M4、G0–G4、待回答问题 |
