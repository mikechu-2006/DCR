# Fixed180 SOTA 排序方法与复现

截至 2026-12-04，DCR 在 `fixed180_a995` 的 H4c s1 对照中，表现最好的配置是**冻结 D300k 编码器、重训逐窗 ChartHead、按音符判定数做 p=2 幂平均，再接 ext5**。测试集 record NLL 为 **0.524076**，纯 D 为 **0.538230**。这是同一划分和 seed 0 下的最佳候选。p=2 与 p=1 的 test ext5 差值为 −0.002391，账号和谱族配对 95% 区间为 [−0.006017, +0.001170]。[实验表](../results/unified/fixed180_a995_s1/d300k_lp/table.md) · [指标和配对区间](../results/unified/fixed180_a995_s1/d300k_lp/uniform_lr/metrics.json)

## 方法

```mermaid
flowchart TD
    A[".osu 谱面"] --> B["16 秒窗口，最多 24 个"]
    B --> C["冻结 D300k 编码器"]
    C --> D["对有效帧取均值并做 L2 归一化"]
    D --> E["逐窗 ChartHead 加非负截断"]
    E --> F["以音符判定数加权的 p=2 幂平均"]
    F --> G["纯 D"]
    G --> H["在 val 拟合的 ext5 线性组合和 β"]
    I["MSD、Sunny、音符数、OD、时长"] --> H
```

**D300k** 以 a20d 的自监督预训练权重初始化。在 fixed180 train 上以同玩家谱面对的 Bradley–Terry（BT）损失和 `mf_dot` 教师签名均值为监督，微调编码器顶部四层及读出。这里使用第 7,198 步的快照，累计 **300,026** 个训练 pair views。[D300k 原训练及命令](../results/unified/fixed180_a995_s1/table.md#复现) · [快照清单](../runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/checkpoint_manifest.json)

**逐窗读出。** 冻结 D300k 后，将谱面切为不重叠的 16 秒窗口，取前 24 窗，最长覆盖 384 秒。窗口内对有效编码帧取均值，再做 L2 归一化，得到 512 维向量 $u_w$。ChartHead 由 LayerNorm、512→256 线性层、GELU、Dropout（训练时 0.1）和 256→1 线性层组成。每个窗口的分数是 $s_w=\max(0,\mathrm{ChartHead}(u_w))$，$n_w$ 为窗内的音符起点数。谱面纯 D 分数是

$$
D_m=\left(\frac{\sum_w n_w s_w^p}{\sum_w n_w}\right)^{1/p},\qquad p=2.
$$

实现里谱面分数的数值下限为 `1e-6`。从 D300k 的原 ChartHead 初始化并仅更新该头。原版 D300k 先聚合窗口向量再打分，本方法先对每窗打分再聚合标量。四个 p 都使用同一个 seed、Adam 学习率 `1e-3` 和 weight decay `1e-4`。高 p 的数值缩放在开根后还原，各臂的 BT 损失在同一分数尺度上训练。[窗口提取](../scripts/embed_pretrained_windows.py) · [ChartHead](../scripts/step2_chart_encoder.py#L179) · [重训实现](../scripts/fit_charthead_lp.py)

**训练与评测。** 按玩家的 180 天战绩段保留每张谱的最佳 ACC，纳入至少打过两次、最佳 ACC 大于 90% 且至多 99.5% 的段 × 谱面记录。对同一玩家段的两张谱 A、B，若 A 的最佳 ACC 更高，则 $y=1$，平局为 $0.5$。BT 用 $D_B-D_A$ 预测 $y$。头部训练对 9,147,289 个训练谱面对等权计算损失。评测时，包含 $n$ 条记录的玩家段，每个对的权重为 $2/(n-1)$。主指标为加权 NLL。val 用于选 checkpoint 和拟合校准参数，test 同时留出账号和谱族。[数据集构建](../data/processed/README_fixed180.md) · [评测实现](../results/unified/fixed180_a995_s1/d300k_lp/uniform_lr/evaluate.py)

**ext5 校准。** 对 D 和下表五项辅助特征，以 val 谱面的均值和总体标准差做 z-score。用 val 的 record 权重拟合加 L2 正则（$\lambda=10^{-3}$）的 BT 线性组合 $S=\sum_i a_i z_i$，再用 val 拟合正的 $\beta$。预测 A 的最佳 ACC 高于 B 的概率为 $\sigma(\beta(S_B-S_A))$。纯 D 单独拟合自己的正 $\beta$。以下参数对应已归档的 p=2 第 280 步权重，时长单位为秒。[ext5 拟合实现](../scripts/eval_d_ext5_fixed180.py)

| 特征 | val 均值 | val 标准差 | ext5 系数 |
|---|---:|---:|---:|
| $D$ | 1.6254738407 | 1.6587645707 | 1.2033241047 |
| MinaCalc `msd_overall` | 15.0224957112 | 6.1840085095 | 0.2186305852 |
| `sunny_star` | 3.7732327202 | 1.4159567836 | 0.4861218534 |
| `log1p(n_notes)` | 6.9997770819 | 0.8174433048 | −0.5315166153 |
| OD | 7.5629103448 | 0.7373996803 | 0.1065602620 |
| `log(hit_length)` | 4.8756400369 | 0.5056297260 | 0.3216517377 |

ext5 组合分的 $\beta=1.0240837629$。直接用未标准化的纯 D 分差时，$\beta=0.8793282878$。重训后的分数使用该次 val 的统计量、权重和 $\beta$。[p=2 权重和原始分数](../results/unified/fixed180_a995_s1/d300k_lp/uniform_lr/runs/p2/)

## 复现准备

在 DCR 仓库根目录用 Bash 执行。HPC 原训练在 `i64m512u` CPU 分区完成，每臂 16 个 CPU，Slurm 数组作业为 `14327424`。HPC 使用 `~/venvs/torch-cu128/bin/python`，Python 3.11.9、PyTorch 2.11.0+cu128，头部训练张量位于 CPU。本地可用 Python 3.13 和 [CPU 依赖](../requirements-cpu.txt)。指标复算依赖 NumPy 2.3.5、pandas 2.3.3、SciPy 1.16.3、PyArrow 21.0.0。

```bash
REPO=$(pwd -P)
BASE="$REPO/results/unified/fixed180_a995_s1"
EXP="$BASE/d300k_lp/uniform_lr"
SPLIT="$REPO/data/processed/step1_h4c_fixed180_a995_split.parquet"
META="$REPO/data/processed/beatmap_meta_full.csv"
NATIVE="$BASE/eval_300k/scores_d_ext5.parquet"
CKPT="$REPO/runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt"
WIN="$REPO/.tmp_shared/f180/d300k_bld"
WORK=$(mktemp -d "$EXP/repro.XXXXXX")
PY=${DCR_PYTHON:-python}

export PYTHONPATH="$REPO/scripts:$REPO/data2vec_main${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
```

| 产物 | 用途 |
|---|---|
| [fixed180 s1 split](../data/processed/step1_h4c_fixed180_a995_split.parquet) 和 [谱面元数据](../data/processed/beatmap_meta_full.csv) | 构造谱面对及账号 × 谱族 bootstrap |
| [native 谱面分数表](../results/unified/fixed180_a995_s1/eval_300k/scores_d_ext5.parquet) | 共同谱面、native 参照及五项外部特征。评测重新拟合各臂自己的 ext5 权重 |
| [D300k checkpoint](../runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt) | 抽取窗口向量，并提供 ChartHead 的训练初值 |
| [本地缓存校验清单](../.tmp_shared/f180/d300k_bld/verified.json) | bld 的 D300k 合并缓存及 SHA-256。HPC 已有副本，路径为 `$BASE/d300k_lp/refit_order.iis6rM/.tmp_shared/f180/d300k_bld` |
| [四臂归档](../results/unified/fixed180_a995_s1/d300k_lp/uniform_lr/runs/) | 每个 `p{1,2,4,8}/` 下含 `head_p*.pt`、各 split 的谱面打分、`metrics.json` 和训练曲线。HPC 作业归档位于 `$BASE/d300k_lp/uniform_lr.UGEWtg` |

迁移到另一份 checkout 时，先同步相应的分数、缓存和权重。D300k checkpoint 的 SHA-256 为 `51309ee1dafba57b9264ba1b81eb5c00b2f49c380bacc9bc182374199b4e64d0`，fixed180 s1 split 的 SHA-256 为 `8b5f7816b930b4ca976c8552f62ae463544a84a9de4c2543a17517d50d18a710`。用 `sha256sum "$CKPT" "$SPLIT" "$WIN"/win_{train,val,test}.npz` 核对文件。

## 用归档分数复算指标

这条命令复用训练好的四个头输出的谱面分数，重新拟合 val 校准和 ext5，并重算 600 次账号 × 谱族配对 bootstrap。

```bash
"$PY" "$EXP/evaluate.py" \
  --runs "$EXP/runs" --native-scores "$NATIVE" \
  --split "$SPLIT" --meta "$META" --reps 600 \
  --out "$WORK/archived_metrics.json"
```

评测应覆盖 **1,450 张 val 谱与 96,098 个 val pairs**，以及 **1,357 张 test 谱与 838,959 个 test pairs**。`best_power_by_val_D` 应为 2。指标保留六位小数时应为下表数值。[参考指标](../results/unified/fixed180_a995_s1/d300k_lp/uniform_lr/metrics.json)

| 方法 | 选中步数 | Val pure D | Test pure D | Test D + ext5 |
|---|---:|---:|---:|---:|
| 原版 D300k | — | 0.568679 | 0.550737 | 0.531720 |
| p=1 | 280 | 0.552241 | 0.542886 | 0.526467 |
| **p=2** | **280** | **0.549421** | **0.538230** | **0.524076** |
| p=4 | 150 | 0.552608 | 0.540031 | 0.525759 |
| p=8 | 170 | 0.556658 | 0.545330 | 0.529629 |

## 用窗口缓存重训 ChartHead

在 HPC 仓库根目录完成上面的变量设置后，将 `WIN` 指向该机器的缓存目录。用 Slurm 在 CPU 节点各跑一臂，数组下标 0–3 分别对应 p=1、2、4、8。训练每 10 步用拟合 β 后的 val pure D NLL 选 checkpoint，预算 300 步，耐心 80 步，梯度范数裁剪为 1.0。[Slurm 脚本](../results/unified/fixed180_a995_s1/d300k_lp/uniform_lr/train.sbatch)

```bash
WIN="$BASE/d300k_lp/refit_order.iis6rM/.tmp_shared/f180/d300k_bld"
mkdir -p "$WORK/runs"
JOB=$(/opt/slurm/bin/sbatch --parsable \
  --partition=i64m512u --array=0-3 --cpus-per-task=16 \
  --mem=10G --time=00:20:00 --job-name=dcr-f180-pool-refit \
  --output="$WORK/slurm-%A_%a.out" --error="$WORK/slurm-%A_%a.err" \
  "$EXP/train.sbatch" "$REPO" "$REPO/scripts/fit_charthead_lp.py" \
  "$WIN" "$WORK/runs" 1e-3)
/opt/slurm/bin/sacct -j "${JOB%%;*}" -X -o JobID,State,Elapsed,ExitCode
```

用本机或已分配的 CPU 节点复现单臂时，直接运行下列命令。如需整组对照，将 `p` 依次设为 1、2、4、8。此入口默认采用统一学习率和同尺度的幂平均。历史学习率和分数变换可通过 `--legacy-power-training` 启用。

```bash
p=2
"$PY" "$REPO/scripts/fit_charthead_lp.py" \
  --ckpt "$CKPT" --win-dir "$WIN" --split-table "$SPLIT" \
  --powers "$p" --loss bt --lr 1e-3 --wd 1e-4 \
  --steps 300 --eval-every 10 --patience 80 --calibrate-val \
  --threads 16 --out-dir "$WORK/runs/p$p"
```

四臂完成后，将复算指标命令中的 `--runs "$EXP/runs"` 改为 `--runs "$WORK/runs"`，并将输出改为 `"$WORK/refit_metrics.json"`。比较种子、缓存哈希、选中步数、谱面覆盖和六位小数 NLL；硬件和 Torch 构建差异可能带来浮点偏差。

## 从 D300k checkpoint 重建窗口缓存

将输出写入新的缓存目录。提取器从 checkpoint 读取输入通道和 100 Hz、16 秒配置。CPU 提取应在计算节点运行，耗时长于头部重训。

```bash
WIN="$WORK/d300k_win"
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 "$PY" \
  "$REPO/scripts/embed_pretrained_windows.py" \
  --ckpt "$CKPT" --split-table "$SPLIT" \
  --osu-dir "$REPO/data/osu_cache" --out-dir "$WIN" \
  --max-windows 24 --device cpu
```

检查三个合并文件中的 `u`、`p`、`ptr`、`chart_ids`。归档 train / val / test 分别覆盖 **12,964 / 1,450 / 1,357** 张谱和 **127,531 / 14,324 / 15,668** 个窗口。使用分片提取时，给各进程传入相同的 `--num-shards` 和互异的 `--shard-index`，全部完成后运行 [merge_window_shards.py](../scripts/merge_window_shards.py)。归档 manifest 的数量来自单个分片，完整覆盖以最终 NPZ 为准。[缓存校验清单](../.tmp_shared/f180/d300k_bld/verified.json)

从更上游重建行为划分，按 [fixed180 数据说明](../data/processed/README_fixed180.md) 生成 H4c s1 的 `split.parquet`，再用生成的 split 重拟合教师签名并训练 D300k。使用 [原训练复现命令](../results/unified/fixed180_a995_s1/table.md#复现) 和 [输入产物来源](../results/unified/fixed180_a995_s1/CLOUD_ARTIFACTS.md)，对齐 a20d checkpoint、教师签名和 300k 快照。精确复算历史数字时使用上表中的归档 checkpoint、窗口缓存和谱面分数。
