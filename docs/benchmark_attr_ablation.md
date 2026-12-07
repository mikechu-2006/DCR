# VSRG Dan Benchmark 消融：a0d vs a17d vs a19d vs a20d（isotonic 5 折）

> 2026-11-26。目的：把 DCR 上的结构化属性消融（a20d = base+release+tempo+sv+kiai，
> a17d = a20d 去掉 SV+kiai，a0d = 8ch）放到 **VSRG Dan Benchmark** 上复测。
> 四臂都是 mapset-disjoint D 协议从零训练（16,487 张预训练图）的模型：
a0d = 8ch；a17d = base+release+tempo（17ch）；a19d = a20d − kiai（19ch）；
a20d = base+release+tempo+sv+kiai（20ch）。
> probe 在 randommerge 上以 <code>linear_extra</code>（512d + msd/sunny，λ=1e-3，fit-all）拟合，
> benchmark 1,382 行推理后用 **5 折 chart-group LOCV isotonic** 校准（seed 0，bootstrap 1000）。
>
> 口径警告：benchmark 的 expected 是社区 Dan 标签，不是玩家 ACC 序；MAE 与 DCR 的
> rank-NLL 不可互比。单模型 seed（无多 seed 重训）。

## 1. 主表（isotonic OOF，1,382 行）

| 方法 | MAE | RMSE | Spearman | Kendall | MAE 95% bootstrap CI |
|---|---:|---:|---:|---:|---:|
| **A0D**（8ch） | 0.4947 | 0.7680 | 0.8444 | 0.7059 | [0.4654, 0.5273] |
| **A17D**（17ch = a20d − SV/kiai） | 0.4472 | 0.6914 | 0.8539 | 0.7197 | [0.4206, 0.4748] |
| **A19D**（19ch = a20d − kiai） | 0.4435 | 0.7040 | 0.8553 | 0.7210 | [0.4163, 0.4728] |
| **A20D**（20ch = +SV/kiai） | **0.4396** | 0.6832 | 0.8564 | 0.7229 | [0.4130, 0.4677] |
| 参照 D2V_L（旧 8ch D2V baseline） | 0.4527 | 0.6983 | 0.8534 | 0.7185 | [0.4270, 0.4821] |
| 参照 RM_L（CM3P legacy + linear_extra） | 0.4216 | 0.6440 | 0.8652 | 0.7332 | [0.3965, 0.4481] |
| 参照 M1_L（CM3P legacy MLP） | 0.7411 | 1.4485 | 0.8437 | 0.6957 | [0.6810, 0.8054] |
| 参照 Sunny isotonic（published） | 0.3367 | 0.5376 | 0.9060 | 0.7914 | [0.3155, 0.3587] |
| 参照 msd isotonic | 0.6286 | 1.0077 | 0.7849 | 0.6403 | [0.5882, 0.6697] |
| 参照 external linear | 0.6568 | 0.8642 | 0.9021 | 0.7856 | [0.6297, 0.6883] |
| constant | 1.9195 | 2.8995 | -0.0094 | -0.0073 | [1.8151, 2.0377] |

## 2. 配对 DeltaMAE（chart_group bootstrap 1000；负 = 前者更好）

| 比较 | 全 1,382 行 | clean 子集（1,165 行） |
|---|---:|---:|
| A17D − A0D | **-0.0475 [-0.0651, -0.0307]** | **-0.0482 [-0.0678, -0.0298]** |
| A19D − A17D（SV 的边际贡献） | -0.0037 [-0.0207, +0.0138]（P=0.68） | -0.0018 [-0.0204, +0.0188] |
| A20D − A19D（kiai 的边际贡献） | -0.0040 [-0.0191, +0.0120]（P=0.67） | -0.0069 [-0.0248, +0.0093] |
| A20D − A17D（SV+kiai） | -0.0076 [-0.0247, +0.0092]（P=0.82） | -0.0087 [-0.0283, +0.0110] |
| A19D − A0D | **-0.0512 [-0.0711, -0.0319]** | **-0.0500 [-0.0713, -0.0279]** |
| A20D − A0D | **-0.0551 [-0.0759, -0.0367]** | **-0.0569 [-0.0788, -0.0337]** |
| A19D − D2V_L | -0.0092 [-0.0287, +0.0109]（P=0.83） | -0.0124 [-0.0333, +0.0099] |
| A20D − D2V_L | -0.0131 [-0.0322, +0.0043]（P=0.93） | -0.0194 [-0.0388, +0.0010] |
| A19D − RM_L | +0.0219 [-0.0017, +0.0465]（P=0.036） | +0.0181 [-0.0081, +0.0460] |
| A20D − RM_L | +0.0180 [-0.0054, +0.0429]（P=0.066） | +0.0112 [-0.0151, +0.0383] |
| A17D − D2V_L | -0.0055 [-0.0238, +0.0111] | -0.0107 [-0.0288, +0.0079] |

clean 子集 = 排除 benchmark 中 osu_beatmap_id 出现在 randommerge probe 训练图里的 217 行
（README 记录约有 201 个重叠 bid，按 osu id 计 217 行）。结论在 clean 子集上不变。

## 3. 分桶（isotonic OOF，MAE）

按 family：

| family | n | A0D | A17D | A19D | A20D | RM_L | D2V_L |
|---|---:|---:|---:|---:|---:|---:|---:|
| rc（rice） | 1246 | 0.4302 | 0.3956 | 0.3874 | **0.3842** | 0.3655 | 0.3986 |
| ln | 102 | 1.2393 | 1.0808 | 1.0640 | **1.0371** | 1.0733 | 1.0927 |
| course | 34 | 0.6263 | **0.4404** | 0.6398 | 0.6782 | 0.5227 | 0.5174 |

按 pattern：

| pattern | n | A0D | A17D | A19D | A20D | RM_L | D2V_L |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 285 | 0.4504 | 0.3677 | 0.3715 | **0.3397** | 0.3905 | 0.4322 |
| ln | 102 | 1.2393 | 1.0808 | 1.0640 | **1.0371** | 1.0733 | 1.0927 |
| jack | 411 | 0.5206 | 0.4809 | 0.4582 | 0.4643 | **0.4127** | 0.4714 |
| tech | 238 | 0.3950 | 0.3586 | 0.3725 | 0.3628 | **0.3548** | 0.3636 |
| stamina | 312 | **0.3195** | 0.3367 | 0.3200 | 0.3355 | 0.2886 | 0.2987 |
| course | 34 | 0.6263 | **0.4404** | 0.6398 | 0.6782 | 0.5227 | 0.5174 |

按难度带（expected 的 low/mid/high）：

| band | n | A0D | A17D | A19D | A20D | RM_L | D2V_L |
|---|---:|---:|---:|---:|---:|---:|---:|
| low | 192 | 1.1496 | **1.0114** | 1.0227 | 1.0366 | 0.9299 | 1.0311 |
| mid | 523 | 0.3311 | 0.3137 | 0.3074 | **0.3001** | 0.3058 | 0.3112 |
| high | 667 | 0.7063 | 0.5885 | 0.5838 | 0.5796 | **0.5241** | 0.6232 |

## 4. 读法

1. **属性通道在 Dan benchmark 上明确有效**：8ch → 20ch 的 MAE 从 0.4947 降到 0.4396
   （配对 −0.0551，CI 排除 0）；这个量级与 DCR 上 a20d 的 rank-NLL 增益方向一致。
2. **增益主要来自 tempo/beat/bar**：A17D（删掉 SV+kiai）已经到 0.4472，比 A0D 好 0.0475
   （CI 排除 0）；再加 SV/kiai 只再降 0.0076（CI 跨 0），拆开看 **SV 与 kiai 各约
   −0.0037（P=0.68）/ −0.0040（P=0.67），都远未显著**。**这与 DCR rank-NLL 消融相反**
   ——那里 SV/kiai 几乎承担全部增益（a17d 约等于 a0d，去掉后相对 a20d +0.023）。
   可能原因：(a) 两个标签轴不同——Dan 是社区难度分级，更偏读谱/速度/视觉难度，而 DCR 是
   玩家 ACC 序；(b) benchmark 只有 1,382 行，0.008 低于该口径可检测量级；(c) probe 训练集
   不同（randommerge）。**不能据此说 SV/kiai 无难度信息，只能说不显著**。
3. **相对既有方法**：A20D 点估计优于旧 D2V_L（0.4527）与 M1_L，配对差 CI 跨 0（不显著）；
   A19D 与 A20D 几乎重合（−0.004），A19D 对 RM_L +0.0219（P=0.036，full 集边缘；
   clean 子集 +0.018 不显著）。A20D 对 RM_L +0.0180（P=0.066），仍差于 published
   Sunny isotonic（0.3367）。
   与 README 既有结论一致：DCR 系内容模型没有超过 Sunny，D2V 也没有稳定超过 RM_L。
4. **分桶**：增益在 rc/speed/ln 最明显；A20D 在 speed（0.3397 vs RM_L 0.3905）和 ln
   （1.0371 vs RM_L 1.0733）优于 RM_L；jack/stamina/course 上不如 RM_L，且 course 只有
   34 行、A17D/A20D 排序不稳。高难度带（n=667）A20D 0.5796 vs RM_L 0.5241，仍有差距。
5. **不能说的**：单模型 seed；Dan 标签是外部主观分级；MAE 与 DCR rank-NLL 不可互比；
   clean 子集仅按 osu id 重叠剔除，未做 randommerge 之外的外部训练泄漏分析。

## 5. 复现

~~~bash
# 1) 四臂 ckpt：HPC ~/DCR/data2vec_main/runs/attr_d/{a0d,a17d,a19d,a20d}/checkpoints/last.pt
#    对每个臂编码全量 21,949 图 + benchmark 1,382 图（GPU）：
#    scripts/slurm/bench_attr_extract.sbatch  (ARM=a0d|a17d|a20d)
# 2) 本地/CPU：randommerge linear_extra 拟合 + benchmark 推理 + calibrate
bash scripts/local_bench_attr.sh
# 输出：
#   results/benchmark_attr/models/{A0D,A17D,A19D,A20D}-full.pt
#   results/benchmark_attr/pred/{A0D,A17D,A19D,A20D}.parquet
#   results/benchmark_attr/eval/{summary.csv,metrics.json,per_group.csv,oof.parquet,candidates/}
~~~

说明：HPC 上 CPU probe 先被外部 scancel，之后 i64m512u 排队 Priority、debug 又触发
账号级 MaxJobsPerAccount，因此 probe+校准全部改在本机 8 核完成
（[scripts/local_bench_attr.sh](../scripts/local_bench_attr.sh)、
[scripts/local_bench_a19d.sh](../scripts/local_bench_a19d.sh)）；benchmark_calibrate_eval.py
的 RUNS 里新增了 A0D/A17D/A19D/A20D 四个 key。
