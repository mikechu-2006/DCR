# Fixed-180 / 99.5% ACC P4：D 重训与 D_ext5

2026-12-03 · cohort: `data/processed/step1_h4c_fixed180_a995_split.parquet`
（train 406,798 / val 39,367 / test 102,782 行；train 13,035 / val 1,459 / test 1,357 图）

## 一句话

在 fixed180_a995 上从 H4c a20d 预训练**重训 D**（a20d E1+E3、1M pair views、seed 0，
跨窗口池化按**判定数**加权），再在 fixed180 val 上重拟合 **D_ext5** 外挂栈并在 test 冻结评测：
**D_ext5 record NLL = 0.535823**，比 D 单独 **0.561534** 低 **0.02571**
（95% account×mapset CI [−0.03602, −0.01698]）。300k 快照 D_ext5 = 0.531720，
点估计更低，但 1M−300k 差异不显著（CI 跨零）。

## 协议

- 主口径：**record-weighted within-player pair NLL**（每个 (player segment, chart) 记录等权，
  pair 权重 2/(n−1)）；pair / macro 为次口径。β 在 val 上按各口径拟合，test 冻结。
- 覆盖：test **1,357/1,357 图、102,782 行、16,080 个 player segment、838,959 个 test pairs**；
  val 可用 **1,450/1,459 图**（9 张无 `data/osu_cache` 的图无法打分）、39,351 行、96,098 pairs。
- D_ext5 = 在 D 上做线性外挂栈：`d = Σ w_k z(x_k)`，特征
  `[D, msd_overall, sunny_star, log_n=log(1+n_notes), od, log_len=log(hit_length)]`；
  z-score 用 **val 图**统计量；pairwise BT NLL + L2=1e-3，在 **val** 上拟合后冻结。
  test 从未参与栈拟合或 β 拟合。
- 显著性：account（`player_id_base`）× mapset 的 Poisson(1) 成对重采样，600 次，95% 区间。
- 描述指标：逐 player segment l 加权 Spearman（min_l=10；本 cohort 有 3,392 个 segment 入样，
  score 与 loss 同向，loss 越高越难）。

## D 重训（fixed180）

- 教师签名：在 **fixed180 train** 上重建（mf_dot，dim 8，60 epochs，64 reference players）；
  held-out rank-NLL 相对 bias **−0.01585**；签名覆盖 13,035 张 train 图。
  产物：`results/d2v_e1_e3/teacher/f180/`。
- 学生：a20d E1+E3（`--task teacher --aux mean --teacher-weight 1.0`，top-4 FT，
  `--align-aux-head`，bf16，seed 0），1M pair views；300k 快照保留。
- **池化改动**：chart 向量不再按“窗口内有效帧均值 → 跨窗口按有效帧数加权”，
  改为**跨窗口按窗口内 note onset 判定数加权**；权重以可微乘子进入前向与反向。
  训练与 val/test/300k 打分使用同一实现（`scripts/step2_chart_encoder.py` 的
  `window_note_counts` / `encode` / `encode_charts`）。
- 实际训练：24,051 steps、1,000,017 pair views、9,291 s（≈2h35m）、bad_batches=0；
  可用 train 图 12,964/13,035（71 张无 osu 文件，与旧 s1 训练同样跳过）；
  300k 快照在 step 7,198 / 300,026 pairs。
- checkpoint：`runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/last.pt`
  sha256 `5072a920cfa1e282389936456e45ba73c96ecc8dfb6257a150546bd891175369`。

## 主表：1M D（D_ext5 headline）

| method | record NLL | pair NLL | macro NLL | β (record) | lw Spearman |
|---|---:|---:|---:|---:|---:|
| D | 0.561534 | 0.561295 | 0.566163 | 1.6897 | 0.5891 |
| D_ext2 (msd+sunny) | 0.539729 | 0.541419 | 0.543655 | 1.0236 | — |
| D_ext4 (ext2+log_n+OD) | 0.537677 | 0.539649 | 0.541489 | 1.0250 | — |
| **D_ext5** (ext4+log_len) | **0.535823** | **0.537427** | **0.539941** | **1.0344** | **0.6318** |
| D_ext_len_od (msd+sunny+log_len+OD) | 0.538807 | 0.540750 | 0.542464 | 1.0246 | — |
| D_len_od_only (log_n+log_len+OD) | 0.557654 | 0.558202 | 0.561532 | 1.0330 | — |

- D_ext5 − D record：**−0.02571**，95% CI **[−0.03602, −0.01698]**。
- D_ext5 栈权重（顺序 `[D, msd, sunny, log_n, od, log_len]`）：
  `[1.2761, 0.3737, 0.6292, −0.7510, 0.0974, 0.4198]`；
  val z-score μ = `[−1.6250, 15.0225, 3.7732, 6.9998, 7.5629, 4.8756]`，
  σ = `[1.8055, 6.1840, 1.4160, 0.8174, 0.7374, 0.5056]`。
- 其它变体相对 D 的 record 差值：ext2 −0.02181、ext4 −0.02386、
  ext_len_od −0.02273、len_od_only −0.00388。

## 预算与迁移对照

| 分数 | record NLL | pair NLL | macro NLL | β (record) | lw Spearman |
|---|---:|---:|---:|---:|---:|
| D 300k 快照 | 0.550737 | 0.551706 | 0.555728 | 1.7534 | 0.6045 |
| **D_ext5 300k 快照** | **0.531720** | 0.534141 | 0.536015 | 1.0382 | 0.6375 |
| D（旧 H4c s1 ckpt，zero-shot） | 0.563026 | 0.561084 | 0.570836 | 1.2098 | — |
| D_ext5（旧 s1 ckpt + fixed180 val 重拟合，zero-shot） | 0.541717 | 0.539468 | 0.550899 | 1.0187 | — |

- D_ext5 300k − 1M record：−0.00410，95% CI [−0.01215, +0.00320]。
- D 300k − 1M record：−0.01080，95% CI [−0.02522, +0.00165]。
- 300k 快照 D_ext5 − D：−0.01902，95% CI [−0.03022, −0.01186]。
- zero-shot D_ext5 − D：−0.02131，95% CI [−0.03104, −0.01061]。
- 同一 test pair 集（838,959）上比较；zero-shot 的 val 少 1 张图（1,449 / 96,097 pairs）。

## 解释与 caveats

- **1M 不如 300k（点估计）**：fixed180 上 D 1M 比 300k 高 0.0108 record NLL，
  与旧 H4c s1（1M 更好）方向相反；两个 95% CI 都跨零，因此不宣称预算反转，
  但 1M 在本 cohort 上没有显示出比 300k 更优。可能原因：fixed180 标签更窄/更噪，
  1M 继续训练在该标签上过拟合；单 seed，无法区分 seed 噪声。
- **D_ext5 增益比旧表大**：旧 H4c s1 上 D_ext5 − D record ≈ −0.0065；
  本 cohort 为 −0.0257。这不是同一标签/同一 D 的横向比较（D 已在新 cohort 重训，
  标签是 fixed180 best-ACC），不能把差值直接解释为“外挂特征变强”。
- **栈与 β 都在 val 上拟合**：与旧 D_ext5 协议一致，但两个参数集共用 96,098 个 val pairs，
  仍有轻微乐观偏差；test 未参与任何拟合。
- **判定数加权池化未做消融**：旧“按有效帧数加权”的 fixed180 run 在 67% 时被中止，
  存档在远端 `train/D_poolmean_partial_s1/`，没有同预算的 1M 旧池化对照；
  因此本表只报告新池化 D，不声称池化改动的增益。
- **val 覆盖**：D 可打分 1,450/1,459 图；其中 `1332461` 可被 D 打分但不在
  `h4c_a20d_core_states` val cache 中，所以若与 core-cache 新臂（S/DS/T）同表，
  common val 会变成 1,449 图 / 96,097 pairs；本报告未与那些新臂合并。
- **单 seed、无早停**：D 为 model seed 0，1M 固定预算；未给 seed/bootstrap 之外的训练噪声区间。
- 绝对 NLL 不可跨 cohort 与旧 [table.md](../full_p4_s1/table.md) 直接比较。

## 仅预训练（frozen a20d + linear probe，无 fine-tune）

编码器完全冻结：H4c a20d SSL checkpoint（step 15,940），chart embedding 用与 D 相同的
判定数加权池化；只在 fixed180 **train** 的 406,694 行 / 9,147,289 个 within-player pairs
上拟合一个 512-d 线性 BT head（L2=1e-3），编码器不更新。拟合 NLL 0.622608，
train NLL（β 在 train 拟合）0.605828，train β 1.2976。

| method | record NLL | pair NLL | macro NLL | β (record, val 拟合) |
|---|---:|---:|---:|---:|
| pretrained probe（无外挂） | 0.600689 | 0.598176 | 0.606473 | 1.0123 |
| pretrained + ext5 | **0.562608** | 0.559625 | 0.573090 | 1.0411 |
| pretrained + ext2 | 0.571703 | 0.569690 | 0.580186 | 1.0165 |
| pretrained + ext4 | 0.570677 | 0.568536 | 0.579332 | 1.0186 |
| pretrained + ext_len_od | 0.572701 | 0.570701 | 0.580959 | 1.0171 |
| pretrained + len_od_only | 0.603371 | 0.601347 | 0.608351 | 1.0154 |

- pretrained + ext5 − pretrained probe：**−0.03808**，95% CI [−0.05249, −0.02125]。
- 与 D 对比：冻结预训练 probe 的 record 0.6007 比 D 的 0.5615 差 **+0.0392**；
  即 behavior fine-tune 本身贡献约 0.039 record NLL。ext5 能补回一部分（0.5626），
  但仍比 D_ext5（0.5358）差 0.0268。
- 该 probe 的 train/val 覆盖与 D 相同（1,450 val / 1,357 test 图）；β 仍在 val 上拟合。

## β 在 train 拟合的指标

D / D_ext5 的 β_train 在 **2,500 张随机 train 图 / 358,582 pairs** 上拟合（全量 12,964 张
train 图另需打分）；pretrained probe 的 β_train 在全部 9,147,289 个 train pairs 上拟合。
β_train 冻结后评 val/test：

| arm | β_train | test record | test pair | test macro | test record（β_val 对照） |
|---|---:|---:|---:|---:|---:|
| D 1M | 1.9287 | 0.567168 | 0.566894 | 0.571569 | 0.561534 |
| D_ext5 1M | 1.1581 | 0.537818 | 0.540014 | 0.541384 | 0.535823 |
| D 300k | 2.0184 | 0.551196 | 0.553092 | 0.556044 | 0.550737 |
| D_ext5 300k | 1.1941 | **0.530415** | 0.534282 | 0.534055 | 0.531720 |
| pretrained probe | 1.1184 | 0.599548 | 0.597483 | 0.605400 | 0.600689 |
| pretrained + ext5 | 1.0566 | 0.562382 | 0.559457 | 0.572928 | 0.562608 |

- 除 D_ext5 300k（−0.0013）和两个 pretrained 行（约 −0.0002 ~ −0.0011）外，
  β_train 评 test 略差；β_train 普遍大于 β_val（D 1.93 vs 1.69，ext5 1.16 vs 1.03），
  说明 train 分数间距更大/更自信，val-fitted β 是更好的校准。

## 1M 过拟合诊断（train / val / test）

D 1M vs 300k 快照（train NLL 在 2,500 张随机 train 图上，β 在 train 拟合）：

| 指标 | 300k | 1M | 1M − 300k |
|---|---:|---:|---:|
| train record NLL | 0.529862 | **0.513913** | −0.01595 |
| val record NLL | 0.568679 | 0.567959 | −0.00072 |
| test record NLL（β_val 冻结） | 0.550737 | 0.561534 | +0.01080（CI [−0.00165, +0.02522]） |
| 训练 rank loss（日志分箱均值） | ≈0.599 | ≈0.505 | — |

- 支持“1M 继续拟合 train”：train NLL 明显下降、train–val gap 从 0.039 扩到 0.054。
- **不支持经典过拟合**：val 没有变差（略好 0.0007）。
- test 点估计变差但 CI 跨零；且 fixed180 val 是 train players × 留出 chart，test 才是
  held-out players。因此更准确的表述是 **1M 可能在对 train players/训练记录过拟合**，
  val 检测不到，test 的 held-out-player 点估计变差但统计上不显著（单 seed）。

## 复现

远端（AutoDL，`/root/DCR`）：
```bash
# 1. fixed180 teacher signature (37 s)
python scripts/step2_teacher_signature.py --fit \
  --train-table data/processed/step1_h4c_fixed180_a995_split.parquet \
  --tag f180 --dim 8 --epochs 60 --device cpu \
  --reference-players 64 --min-pairs 30 --holdout-frac 0.2 --seed 0 \
  --out results/d2v_e1_e3/teacher/f180/signature.parquet \
  --json results/d2v_e1_e3/teacher/f180/signature.json

# 2. D 1M retrain (judgement-weighted pooling; ~2h35m)
python scripts/step2_chart_encoder.py --task teacher --aux mean \
  --teacher-dim 1 --teacher-weight 1.0 \
  --teacher-signature results/d2v_e1_e3/teacher/f180/signature.parquet \
  --init d2v --config data2vec_main/configs/audio_style_a20.yaml \
  --ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt \
  --freeze topk --unfreeze-blocks 4 --align-aux-head \
  --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
  --osu-dir data/osu_cache --window-sec 16 --frame-hz 100 \
  --windows-per-chart 4 --max-windows 24 --players-per-batch 4 --charts-per-player 6 \
  --pair-views 1000000 --rank-weighting pair --snapshot-pair-views 300000 \
  --patience 0 --eval-every 0 --save-every 0 --export-checkpoint last \
  --log-every 50 --lr-encoder 5e-5 --lr-head 5e-4 --bf16 --device cuda --seed 0 \
  --no-save-optimizer --out-dir runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1

# 3. 300k snapshot scoring
python scripts/step2_chart_encoder.py --task rank --score-only \
  --config data2vec_main/configs/audio_style_a20.yaml \
  --checkpoint runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/views_300000.pt \
  --split-table data/processed/step1_h4c_fixed180_a995_split.parquet \
  --rank-weighting pair --osu-dir data/osu_cache --max-windows 24 --repeat-eval 2 \
  --device cuda --seed 0 --out-dir runs/d2v_e1_e3/h4c/fixed180_a995/300k/D/s1
```

本地：
```bash
python scripts/eval_d_ext5_fixed180.py \
  --d-val results/unified/fixed180_a995_s1/d_scores/d_val_1m.parquet \
  --d-test results/unified/fixed180_a995_s1/d_scores/d_test_1m.parquet \
  --bootstrap-reps 600 --out-dir results/unified/fixed180_a995_s1/eval_1m
```

## 产物

- 本表：`results/unified/fixed180_a995_s1/table.md`
- 汇总 JSON：`results/unified/fixed180_a995_s1/summary.json`
- D 分数：`d_scores/d_{val,test}_{1m,300k}.parquet`（1,450 val / 1,357 test 图）
- 评测：`eval_{1m,300k,zeroshot}/`（`d_ext5_fixed180.json`、`metrics_d_ext5.csv`、
  `scores_d_ext5.parquet`）
- 训练/打分日志：`logs/`
- 权重：checkpoint 内嵌 sidecar 未改；外挂栈权重见 `eval_1m/d_ext5_fixed180.json`
