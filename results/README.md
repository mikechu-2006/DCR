# results/ —— 实验结果索引

本目录只放**能被文档直接引用的小体积产物**（JSON / CSV / Markdown / PNG），以及
可重建的大产物子目录。原始 dump、训练中间件与 `experiments/` 不入库；每个数字都应
能对应到下表的「生成」命令与「解读」文档。

> 2026-11 整理：`rank_eval_1k_*` 收进 `rank_eval_1k/`；`minacalc_whitelist_stats/`
> 与 `verify_native_vs_modified.*` 收进 `minacalc/`。2026-11-23：初始稀疏矩阵
> 填充 / MSE 支线（`mirt_cnonneg_1k/`、旧 clean 口径的 `step2_1k/`）退役，移入
> `legacy/results/initial_mse/`；主线只保留 bias / mf_dot 参考基线。

## 目录

| 路径 | 内容 | 生成 | 解读 |
|---|---|---|---|
| [`unified/`](unified/) | **2026-11-27 统一口径重算**：全量 P4（H4c s1）、全量 P2、1k/randommerge 5-seed 的 pair/record/macro 三口径 NLL、train/val 冻结 β、逐玩家 l 加权 Spearman；协议与设置见 [docs/rank_protocol.md](../docs/rank_protocol.md)、机器可读登记 [registry.json](unified/registry.json) | [`scripts/rank_metric_suite.py`](../scripts/rank_metric_suite.py)、[`scripts/make_full_p4_scores.py`](../scripts/make_full_p4_scores.py)、[`scripts/make_full_p2_scores.py`](../scripts/make_full_p2_scores.py)、[`scripts/add_rules_column.py`](../scripts/add_rules_column.py) | [docs/results_unified.md](../docs/results_unified.md) |
| [`rank_eval_1k/`](rank_eval_1k/) | 1k pairbest 上 MinaCalc / osumania_map_analyser 的 rank-NLL（full / msd / LN / RC） | [`scripts/step2_rank_eval.py`](../scripts/step2_rank_eval.py) | [docs/rank_eval.md](../docs/rank_eval.md) |
| [`cm3p_rank_1k/`](cm3p_rank_1k/) | CM3P 内容向量 → per-chart 难度的训练结果、P1/P2/published 评测、新玩家 val、paired ΔNLL | [`scripts/run_cm3p_rank_experiments.py`](../scripts/run_cm3p_rank_experiments.py) | [docs/cm3p_rank.md](../docs/cm3p_rank.md) |
| [`p4_multiseed/`](p4_multiseed/) | P2/P4 5 个**划分种子** × 7 方法的 NLL / Pearson / Spearman、mean/std、配对 Δ；逐 seed 官方评测 JSON | [`scripts/run_p2_p4_multiseed.py`](../scripts/run_p2_p4_multiseed.py) | [docs/p4_multiseed.md](../docs/p4_multiseed.md) |
| [`p4_multiseed_canon/`](p4_multiseed_canon/) | 同一协议的 canon 裁剪内容表复跑（只换 content 表），4 个 embedding 方法 vs legacy 的配对 Δ | [`scripts/run_p2_p4_multiseed.py`](../scripts/run_p2_p4_multiseed.py) `--content-path …`、[`scripts/compare_multiseed_runs.py`](../scripts/compare_multiseed_runs.py) | [docs/p4_multiseed_canon.md](../docs/p4_multiseed_canon.md) |
| [`p2p4_pub/`](p2p4_pub/) | 官方发布 CM3P 向量的重叠子集（4,042 图）上 published / legacy / canon 三臂 × P2/P4 × 5 种子的配对复测 | 同上的 runner（`--split-p2/--split-p4` 指向子集划分） | [docs/p4_multiseed_pub.md](../docs/p4_multiseed_pub.md) |
| [`p4_multiseed_audio/`](p4_multiseed_audio/) | 完整 audio-on 内容表（published 4,037 + local audio 2,782 = 6,819 图）在 P2/P4 上与 audio-off legacy 的同划分配对复测；含数据变更检查 | [`scripts/run_p2_p4_multiseed.py`](../scripts/run_p2_p4_multiseed.py) `--content-path … --split-*`、[`scripts/compare_multiseed_runs.py`](../scripts/compare_multiseed_runs.py)、[`scripts/compare_multiseed_unpaired.py`](../scripts/compare_multiseed_unpaired.py) | [docs/p4_multiseed_audio.md](../docs/p4_multiseed_audio.md) |
| [benchmark_attr/](benchmark_attr/) | a0d/a17d/a20d 三臂的 VSRG Dan Benchmark 消融：三臂内容表、randommerge linear_extra 模型、benchmark 预测、isotonic 5 折 OOF 校准与分桶 | [scripts/slurm/bench_attr_extract.sbatch](../scripts/slurm/bench_attr_extract.sbatch)、[scripts/local_bench_attr.sh](../scripts/local_bench_attr.sh) | [docs/benchmark_attr_ablation.md](../docs/benchmark_attr_ablation.md) |
| [`benchmark/`](benchmark/) | VSRG Dan Benchmark 外部评测：6 个全量模型（M1/M2 + RM-L + D2V-L）的 1,382 图预测、5 折 chart-group isotonic 校准、OOF 指标与候选 CSV | [`scripts/benchmark_manifest.py`](../scripts/benchmark_manifest.py)、[`scripts/benchmark_signals.py`](../scripts/benchmark_signals.py)、[`scripts/run_benchmark_predict.py`](../scripts/run_benchmark_predict.py)、[`scripts/benchmark_calibrate_eval.py`](../scripts/benchmark_calibrate_eval.py)、[`scripts/benchmark_d2v_compare.py`](../scripts/benchmark_d2v_compare.py) | [docs/benchmark_vsrg.md](../docs/benchmark_vsrg.md)、[docs/benchmark_linear_extra.md](../docs/benchmark_linear_extra.md)、[docs/benchmark_d2v.md](../docs/benchmark_d2v.md) |
| [d2v_attr/](d2v_attr/) / [d2v_attr_d_cached/](d2v_attr_d_cached/) | D2V 结构化属性通道 1-seed pilot：Protocol S（8ch ckpt 续训 5 epoch）与 Protocol D（mapset-disjoint 从零 20 epoch，5,204 图 cached set-P4）各 4 臂的 P2/P4/P4-hold/set-P4 rank-NLL，含 CM3P legacy 同 split 参照 | [scripts/hpc_attr_run3.sh](../scripts/hpc_attr_run3.sh)、[scripts/hpc_attr_dprobe2.sh](../scripts/hpc_attr_dprobe2.sh)、[scripts/analyze_attr_pilot.py](../scripts/analyze_attr_pilot.py) | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) |
| [d2v_attr_diag/](d2v_attr_diag/) | 属性臂 C3 mapper-ID probe 与 C4 属性可解码性（逐臂 JSON）；C1 metadata-only 基线 | [scripts/content_mapper_probe.py](../scripts/content_mapper_probe.py)、[scripts/run_attr_diag_all.sh](../scripts/run_attr_diag_all.sh) | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) |
| [d2v_attr_run/](d2v_attr_run/) | pilot 编排日志、job id、sacct、1-seed 汇总表 | [scripts/hpc_attr_run3.sh](../scripts/hpc_attr_run3.sh) 等 | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) |
| [`minacalc/whitelist_stats/`](minacalc/whitelist_stats/) | 白名单 21,949 张图的 MinaCalc 全曲/分段难度分布 | [`scripts/minacalc_whitelist_stats.py`](../scripts/minacalc_whitelist_stats.py) | [report.md](minacalc/whitelist_stats/report.md)、[docs/models.md §4](../docs/models.md) |
| [`minacalc/verify_native_vs_modified.*`](minacalc/) | C++ 原生 MinaCalc 505 与本地 Python 逐区间打分的 120 图核对 | 一次性核对（脚本未入库） | [minacalc/README.md](../minacalc/README.md) |
| [`minacalc/inspect_score_example.txt`](minacalc/inspect_score_example.txt) | `inspect_score.py` 的终端示例（7 维难度） | [`scripts/inspect_score.py`](../scripts/inspect_score.py) | [minacalc/README.md](../minacalc/README.md) |
| [`player_vector_fit/`](player_vector_fit/) | 100 名玩家的 MiniCalc 技能拟合 vs CM3P+MLP 对照 | [`scripts/fit_player_vectors.py`](../scripts/fit_player_vectors.py) | [summary_table.md](player_vector_fit/10k_100/summary_table.md) |
| [`legacy/results/initial_mse/`](../legacy/results/initial_mse/) | 初始稀疏矩阵/MSE 支线的归档结果（mirt、msd 特征、旧 clean 口径）；主线不再使用 | `scripts/step2_predict.py`（历史运行） | [legacy/README.md](../legacy/README.md)、[docs/models.md §2](../docs/models.md) |

## 主结果对应到哪些文件

| 结论 | 文件 | 详见 |
|---|---|---|
| **全量 P4（H4c s1）：DCR+external 0.5630/0.5668/0.5771（三种口径都最好）；内容-only 时 D 臂 pair 0.5685、C 臂 macro 0.5824 反超** | [`unified/full_p4_s1/table.md`](unified/full_p4_s1/table.md)、[`metrics_ext.csv`](unified/full_p4_s1/metrics_ext.csv) | [docs/results_unified.md §2](../docs/results_unified.md) |
| **全量 P2：CM3P + external 线性 0.5762（三种口径都是最好干净方法）** | [`unified/full_p2_s1/table.md`](unified/full_p2_s1/table.md)、[`metrics_common.json`](unified/full_p2_s1/metrics_common.json) | [docs/results_unified.md §3](../docs/results_unified.md) |
| **1k / randommerge P2/P4 三种 NLL 口径与 lw Spearman（5 seeds）** | [`unified/legacy/summary.md`](unified/legacy/summary.md)、[`summary.csv`](unified/legacy/summary.csv) | [docs/results_unified.md §4](../docs/results_unified.md) |
| **固定信号必须校准 β：MSD β=1 时 1.17 > log2，β=0.146 后 0.626** | [`unified/full_p4_s1/metrics.csv`](unified/full_p4_s1/metrics.csv) 的 `nll_beta1` 列 | [docs/results_unified.md §1.2](../docs/results_unified.md) |
| pairbest 口径 A 的 mf_dot dim=8 | [`legacy/results/initial_mse/step2_1k/pair_distinct_dimsweep.txt`](../legacy/results/initial_mse/step2_1k/pair_distinct_dimsweep.txt) | [docs/models.md §2.2](../docs/models.md) |
| MinaCalc `msd_overall`：captured 0.4067 | [`rank_eval_1k/msd.json`](rank_eval_1k/msd.json)、[`full.json`](rank_eval_1k/full.json) | [docs/rank_eval.md §3](../docs/rank_eval.md) |
| analyser Sunny / Daniel：captured 0.472 | [`rank_eval_1k/full.json`](rank_eval_1k/full.json)、[`summary.csv`](rank_eval_1k/summary.csv) | [docs/rank_eval.md §4](../docs/rank_eval.md) |
| LN / RC 子集 | [`ln_mix.json`](rank_eval_1k/ln_mix.json)、[`ln15.json`](rank_eval_1k/ln15.json)、[`rc.json`](rank_eval_1k/rc.json) | [docs/rank_eval.md §4.3–4.4](../docs/rank_eval.md) |
| CM3P 的 P1 / P2 / published 评测 | [`cm3p_rank_1k/rank_eval_p1_final.json`](cm3p_rank_1k/rank_eval_p1_final.json) 等 | [docs/cm3p_rank.md §5](../docs/cm3p_rank.md) |
| 新玩家（player-disjoint）val | [`cm3p_rank_1k/player_disjoint_val.json`](cm3p_rank_1k/player_disjoint_val.json) | [docs/cm3p_rank.md §5.2](../docs/cm3p_rank.md) |
| 配对 ΔNLL 与 95% CI | [`cm3p_rank_1k/paired_delta.json`](cm3p_rank_1k/paired_delta.json)、[`paired_delta_p2.json`](cm3p_rank_1k/paired_delta_p2.json) | [docs/cm3p_rank.md §5.5](../docs/cm3p_rank.md) |
| P2/P4 5 个划分种子：external MLP 0.5660 / 0.5734 | [`p4_multiseed/summary_mean_std.csv`](p4_multiseed/summary_mean_std.csv)、[`summary.md`](p4_multiseed/summary.md) | [docs/p4_multiseed.md §5](../docs/p4_multiseed.md) |
| 完整 audio-on 表：8/8 组合 5/5 种子变好，ΔNLL −0.0076…−0.0218 | [`p4_multiseed_audio/combined_summary.md`](p4_multiseed_audio/combined_summary.md)、[`audio_vs_legacy.md`](p4_multiseed_audio/audio_vs_legacy.md) | [docs/p4_multiseed_audio.md §4.3](../docs/p4_multiseed_audio.md) |
| SV vs kiai 拆分：a19d（a20d − kiai, 19ch）显示 **SV 是更大贡献者**（加 SV −0.0154/−0.0169，加 kiai −0.0079/−0.0069）；SV-only 不抬高 mapper 指纹、kiai 抬高 | [d2v_attr_d_cached/a19d/setp4/summary.csv](d2v_attr_d_cached/a19d/setp4/summary.csv)、[d2v_attr_d_cached/a17d_rerun/setp4/summary.csv](d2v_attr_d_cached/a17d_rerun/setp4/summary.csv)、[d2v_attr_d_cached/a20d_rerun/setp4/summary.csv](d2v_attr_d_cached/a20d_rerun/setp4/summary.csv) | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) 3.5 |
| 组内拆分：删掉 SV+kiai（a17d, 17ch）后 a20d 增益基本消失（Delta vs a20d +0.0233/+0.0238，linear 回到 8ch 水平；masked loss 反而更低） | [d2v_attr_d_cached/a17d/setp4/summary.csv](d2v_attr_d_cached/a17d/setp4/summary.csv)、[d2v_attr_d_cached/a20d_reprobe/setp4/summary.csv](d2v_attr_d_cached/a20d_reprobe/setp4/summary.csv) | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) 3.4 |
| a21d：a20d + 单通道 hitsound 存在性（21ch），set-P4 NLL 比 a20d 差 +0.0083/+0.0049，C3 mapper 略升（0.1553 vs 0.1532）→ 单通道不能规避风格泄漏 | [d2v_attr_d_cached/a21d/setp4/summary.csv](d2v_attr_d_cached/a21d/setp4/summary.csv)、[d2v_attr_run/a21d_table.csv](d2v_attr_run/a21d_table.csv) | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) 3.6 |
| VSRG Dan Benchmark（isotonic 5 折）：a0d 0.4947 / a17d 0.4472 / a19d 0.4435 / a20d 0.4396 MAE；a20d−a0d −0.0551 [−0.0759,−0.0367]；SV（a19d−a17d）−0.0037、kiai（a20d−a19d）−0.0040，均 n.s. | [benchmark_attr/summary_ablation.md](benchmark_attr/summary_ablation.md)、[benchmark_attr/paired_delta.csv](benchmark_attr/paired_delta.csv) | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) 3.7 |
| 属性通道 1-seed pilot：a20d（+tempo/beat/SV/kiai，mapset-disjoint）DeltaNLL -0.0246/-0.0292 vs 8ch | [d2v_attr_run/pilot_table.md](d2v_attr_run/pilot_table.md)、[d2v_attr_d_cached/a20d/setp4/summary.csv](d2v_attr_d_cached/a20d/setp4/summary.csv) | [docs/d2v_attr_results.md](../docs/d2v_attr_results.md) |
| VSRG benchmark：CM3P RM-L OOF MAE 0.4216；D2V-L 0.4527；M1-L 0.7411；Sunny 0.3367 | [`benchmark/eval_rm/summary.md`](benchmark/eval_rm/summary.md)、[`benchmark/eval_d2v/summary.md`](benchmark/eval_d2v/summary.md) | [docs/benchmark_linear_extra.md §5](../docs/benchmark_linear_extra.md)、[docs/benchmark_d2v.md §3](../docs/benchmark_d2v.md) |
| 白名单 MinaCalc 难度分布 | [`minacalc/whitelist_stats/report.md`](minacalc/whitelist_stats/report.md) | [docs/models.md §4](../docs/models.md) |

## 命名与口径

* **`_1k` / `_10k`**：`data/raw` 里对应的 dump tag；数字只在同一 tag 内比较。
* **`_final.json`**：`run_cm3p_rank_experiments.py` 之后用官方 runner 重跑得到的评测；
  同目录下未带 `_final` 的 JSON 是训练时的 quick-eval，**不要引用**。
* **`*.parquet`**：逐谱面信号表（`beatmap_id + <signal>`），是官方评测的输入，可重建。
* **`*_pp.csv`**：逐玩家 Spearman，用于画分布 / 诊断，不参与主表。
* **`captured`** 的分母是 cross-fitted BT ceiling；**不同 map 集 / 不同子集 / 不同
  ceiling 的 captured 不能直接比**（见 [docs/metrics.md §4](../docs/metrics.md)）。
* **RMSE 与 rank-NLL 是两套口径**：clean 的 RMSE、pairbest 的 RMSE、rank-NLL 的 NLL
  三者互不可比，详见 [docs/rank_eval.md §6](../docs/rank_eval.md)。
* **NLL 三口径（2026-11-27 起）**：新表统一同时报 **pair / record / macro**，固定信号的
  sigmoid 尺度 β 只在 train/val 上拟合后冻结；旧 `summary.csv` 的 `nll` 是 pair + strict-pair +
  test 内 β 拟合，二者不能混排。见 [docs/results_unified.md](../docs/results_unified.md)。

## 复现

~~~bash
# rank-NLL：MinaCalc / analyser（ceiling 会缓存到 data/processed/rank_eval_cache/）
python scripts/step2_rank_eval.py \
    --in data/processed/step1_1k_pairbest.parquet \
    --signal-table data/processed/rank_signals_1k.parquet \
    --signals msd_overall --split all --min-l 10 --folds 2 --bootstrap 300 \
    --out results/rank_eval_1k/msd.json

# CM3P → per-chart 难度（约 30 min CPU；--quick 只做烟测）
python scripts/run_cm3p_rank_experiments.py --quick

# P2/P4 5 个划分种子 × 7 方法（CPU；两个进程各 4 线程约 1 h）
python scripts/run_p2_p4_multiseed.py --protocols p2,p4 --seeds 1,2,3,4,5 --threads 6

# 白名单 MinaCalc 分布
python scripts/minacalc_whitelist_stats.py --jobs 8

# 玩家向量拟合
python scripts/fit_player_vectors.py --dataset 10k --players 100 --seed 20261023

# experiments/ 索引（本机，不入库）
python scripts/index_experiments.py
~~~

## 版本控制

* **入库**：JSON / CSV / Markdown / PNG / TXT（小体积、可引用）。
* **不入库**：`*.npz` / `*.parquet` / `*.npy`（由上述命令重建）；
  `experiments/` 整个目录也不入库。
* 删除某个结果目录前，先确认没有 docs 或脚本引用它：`grep -rn "results/<dir>" docs scripts`。
