# 云端产物拉取清单（2026-12-03）

来源：AutoDL 实例 `connect.cqa1.seetacloud.com:43295`（容器 `autodl-container-85724e8e01-cd5b4410`，
RTX 4090 D）。远端工作目录 `/root/DCR` 是数据盘 `/root/autodl-tmp/DCR` 的软链。
本文件记录哪些云端产物已拉回本地、验证过的 sha256、以及哪些大文件/派生缓存刻意没有拉。

## 已拉回本地

### 1. 本次 D 重训（judgement-weighted pooling，fixed180_a995）

| 远端 | 本地 | 大小 | sha256 |
|---|---|---:|---|
| `runs/.../fixed180_a995/train/D/s1/last.pt` | `runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/last.pt` | 308,893,756 | `5072a920cfa1e282389936456e45ba73c96ecc8dfb6257a150546bd891175369` |
| `.../views_300000.pt` | `.../views_300000.pt` | 308,896,948 | `51309ee1dafba57b9264ba1b81eb5c00b2f49c380bacc9bc182374199b4e64d0` |
| `.../metrics.json / config.json / train_log.jsonl / checkpoint_manifest.json` | 同路径 | 94 KB | — |
| `.../1m/D/s1/`, `.../300k/D/s1/` | 同路径 | < 100 KB | — |
| `.../diag/train_score_1m/` | `.../diag/train_score_1m/` | 149 KB | 见 `logs/cloud_2026-12-03/diag` |

### 2. 旧池化（valid-frame weighting）partial run

| 远端 | 本地 | 大小 | sha256 |
|---|---|---:|---|
| `runs/.../train/D_poolmean_partial_s1/views_300000.pt` | `runs/d2v_e1_e3/h4c/fixed180_a995/train/D_poolmean_partial_s1/views_300000.pt` | 308,896,948 | `c582c25d99534e3dc2ebcb744d0be1c81e31aeea6ab8e9434e07217829b807f8` |
| `.../train_log.jsonl / config.json / checkpoint_manifest.json` | 同路径 | 63 KB | — |

该 run 在 67%（670k pair views）被中止；只保留 300k 快照，用于未来“旧池化 vs 判定数加权”消融。

### 3. fixed180 教师签名

- `results/d2v_e1_e3/teacher/f180/` → 本地同路径，23 MB：
  `signature.parquet`（sha256 `49d7c88beefcda3cb0634c6737541a1d41af82a00507a66c7c48a61c3aa277a7`）、
  `signature.json`、`mf_f180_{bias,mf_dot,preds}_F0_dim8_loss.npz`、`teacher_fit_table.parquet`、
  `mf_f180_summary_loss.json`。
- 另有一份副本：`results/unified/fixed180_a995_s1/signature.parquet`。

### 4. 云端另一会话产出的 S / DS / T0 结果（fixed180）

远端 `results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/` 已完整拉回（46 个文件，96 MB）：

- 分数/权重：`prefix_s/`、`prefix_s_prev/`、`prefix_ds/`、`tail_t0/` 下的
  `x_*.parquet`、`w_*.npy`、`metrics_*.json`、`s_range.json`；
  以及 `w_e2.npy`、`x_e2_{mean,threshold}_{val,test}.parquet`。
- 评测/配对：`eval_s_prev.json`、`eval_ds_s_t0.json`、`history_core.json`、
  `iterations.jsonl`、`paired_S_vs_Sprev.json`、`paired_Sprev_vs_DS_E2.json`。
- 前缀 core 缓存（实验实际用到的聚合版，非 3.9G 全量缓存）：
  `prefix_s/cores/{charts,cores}_{train,val,test}.parquet`、
  `prefix_s_prev/cores/...`。

关键 test record NLL（该会话口径，838,959 pairs；与本次 D 评测的图集口径略有差异）：

| 臂 | record NLL | pair NLL | β |
|---|---:|---:|---:|
| S | 0.556961 | 0.555850 | 0.9852 |
| S_prev | 0.556639 | 0.556769 | 0.8940 |
| DS | 0.558842 | 0.557865 | 1.0178 |
| E2 | 0.559046 | 0.558438 | 1.0984 |
| T0 | 0.670940 | 0.671112 | 1.0861 |

### 5. 代码与日志

- 远端 `scripts/*.py|*.sh`、`dcr/core_readout.py`、`data2vec_main/d2v_main/model.py`
  与本地当前工作区**逐字节一致**（已核对 sha256）；另存一份快照到
  `logs/cloud_2026-12-03/code/`，root 脚本存 `logs/cloud_2026-12-03/root_scripts/`。
- 日志：`logs/cloud_2026-12-03/`（`cpu_pipeline.log`、`prefix_prev.log`、
  `dump_prefix_scores.log`、`diag/`）。
- 训练/打分日志也已在 `results/unified/fixed180_a995_s1/logs/` 和 `logs/f180/`。

### 6. 其他

- `data/processed/train_score_split.parquet`（1.7 MB，
  sha256 `2f7d7e45faa6aef134ee77f112d92d9dfefaf21d79a39105f167cfc3eeff1378`）——
  云端诊断打分用的派生 split 表。
- `results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/pretrain/best.pt`（457,291,014 B，
  sha256 `70045e90714f0a142c7b5e6b00e74f7fd6aa70b217119706e3df92df63f30a3b`）——
  本地原本已有同 sha 文件，已核对无需重拉。

## 刻意未拉（体积/可重建）

| 远端 | 大小 | 原因 |
|---|---:|---|
| `data/processed/h4c_a20d_prefix_states/` | 3.9 G | 前缀表示全量缓存；实验聚合版已在 `prefix_s/cores` 拉回，可由 core cache + pretrain 重建 |
| `data/processed/h4c_a20d_prefix_states_prev/` | 3.9 G | 同上（prev 消融） |
| `data/processed/h4c_a20d_core_states/` | 3.9 G | 本地已有同内容缓存（3.9 G） |
| `runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt` | 772 M | 输入权重，不是本轮产物；源在 HKUST HPC `~/DCR/runs/.../pretrain/a20d/checkpoints/last.pt` |
| `data/osu_cache/` 与 `data/osu_cache.zip` | 1.2 G / 184 M | 本地已有同源数据 |
| `runs/.../smoke*/`、`logs/f180_smoke*`、pip cache | 小 | 烟雾测试，无实验价值 |

## 诊断打分（已完成补拉）

- `runs/d2v_e1_e3/h4c/fixed180_a995/diag/train_score_1m/` 与
  `.../diag/train_score_300k/` 均已拉回（各含 d_val/d_test、score_metrics、score_config、
  window_coverage）。
- `logs/cloud_2026-12-03/diag/` 已拉回 `score_train.log` / `score_train_wrap.log`；
  云端诊断脚本 `score_train_diag.sh` 已在 2026-12-03 16:21:19 CST 正常结束。
