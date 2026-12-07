# 整谱预训练 + 线性读出：执行状态

2026-12-04 22:30 · 池化修正完成；主结论见 results_v2

计划：[2026-12-04_full_chart_pretrain_linear_probe.md](plans/2026-12-04_full_chart_pretrain_linear_probe.md)

**修正后结果（主）**：[full_chart_pretrain_linear_probe_results_v2.md](full_chart_pretrain_linear_probe_results_v2.md)
**池化审计**：[full_chart_pooling_audit.md](full_chart_pooling_audit.md)

## 数据

- fixed180_a995 split 表 train 唯一谱 **13,035**；71 张缺 .osu，实际解析 **12,964** 张。
- train 共 **95.09 M token / 13,081 段**；其中 pretrain-fit **90.05 M / 12,409 段**，pretrain-val **5.03 M / 672 段**。
- 段长 mean 7,257、median 6,234、p90 12,282、max 21,000。
- manifest：data/processed/full_chart_segments.parquet（本地 + HPC 已同步）。

## 代码

- dcr/full_chart_data.py：清洗、等分、判定质量 p_i、整谱 roll。
- dcr/full_chart_encoder.py：D256 dense full attention；S256/S512 local ±128 + 32 global；G/L 两种 feedback；student/teacher + EMA。
- scripts/pretrain_full_chart.py：data2vec 预训练、早停、resume、按 epoch 存 checkpoint。
- scripts/extract_full_chart_embed.py：冻结前向，判定数加权 chart embedding，S 臂另存 global 向量。
- scripts/fit_linear_probe_full_chart.py：Gaussian 训练 + BT 对照，测试仍为 rank NLL。
- scripts/slurm/full_chart_pretrain.slurm、full_chart_postprocess.slurm。

## 已验证

- D256 与 S256G 单步 smoke 在 A800 上通过（forward + backward + optimizer step）。
- 关键坑：torch 2.11 的未编译 create_block_mask 会物化 B×H×N×N mask；S 臂 21k 实测 OOM（49 GiB）。改为 torch.compile(create_block_mask, dynamic=True) 后 S smoke 通过，S 全量显存/吞吐正常。
- 块掩码 local/global/feedback 与 dense 参考逐位一致（小序列）。
- 验证 loss 归一化 bug 已修（原实现把 batch sum 再乘 mask 数）；运行中的旧进程仍打 sum，但 checkpoint 与训练不受影响。

## 训练结果（5 个作业全部 COMPLETED）

| 臂 | Job | 实际 epoch | best epoch | best val（sum，旧归一化） |
|---|---:|---:|---:|---:|
| D256 | 14304735 | 10 | 8 | 22,418.2 |
| S256-G | 14305055 | 5 | 2 | 67,930.1 |
| S256-L | 14305056 | 4 | 1 | 40,754.9 |
| S512-G | 14305057 | 3 | 0 | 117,558.2 |
| S512-L | 14305058 | 5 | 2 | 89,246.7 |

- D256 跑满 10 epoch；4 个 S 臂都因 val 不再改善提前停止，best 在很早的 epoch。
- 这是旧 `validate` 的 sum 口径，不能当绝对 NLL；但同一 val 集/同一 mask，趋势可用。
- 早停只影响 checkpoint 选择，不影响线性头评测。

## postprocess（全部 COMPLETED）

| 臂 | Job | 结果 |
|---|---:|---|
| D256 | 14314092 | mean Gaussian/BT 已出 |
| S256-G | 14314093 | mean + global Gaussian/BT 已出 |
| S256-L | 14314094 | mean + global Gaussian/BT 已出 |
| S512-G | 14314095 | mean + global Gaussian/BT 已出 |
| S512-L | 14314096 | mean + global Gaussian/BT 已出 |

- 全部完成；最终表见 [full_chart_pretrain_linear_probe_results.md](full_chart_pretrain_linear_probe_results.md)。
- **2026-12-04 21:00 池化审计**：旧 extractor 的 judgement_mass 没减 start_frame，越界判定被压到段最后一个 token；测试集 690/1,357 张谱受影响，旧实现 10.3058% 的权重在段尾，修正后 0.0591%。**所有 mean 读出作废重算；global 基本不变。** 详见 [full_chart_pooling_audit.md](full_chart_pooling_audit.md)。

## 基线（clean H4c a20d 16 s window24，线性头）

同一 fixed180 pair 口径、2M train pairs；encoder 冻结，无行为 fine-tune：

| 池化 | 头 | full-val test record | clean-val test record |
|---|---|---:|---:|
| valid-token mean | Gaussian | **0.580008** | **0.579681** |
| valid-token mean | BT | **0.576543** | **0.575863** |
| judgement-weighted | Gaussian | 0.586030 | 0.586055 |
| judgement-weighted | BT | 0.584093 | 0.584054 |

（旧文档的 0.581221 / 0.576439 是 valid-token mean、旧 β 协议的数值；新数与 5 臂同协议。逐位复现验证的是 embedding，不是逐位相同的 NLL。）

- 基线来自 `chart_content_d2v_a20d_full_window24.parquet`（H4c a20d，mapset-clean 预训练，B1r window24）。
- 之前用的 `chart_content_d2v_a20d_prod` 是 product SSL，预训练见过全部 21,949 图（含 fixed180 val/test），是 leaky/transductive baseline；其 0.5707 偏乐观，已弃用。
- S/DS/E2 的 fixed180 record 参照：0.556961 / 0.558842 / 0.559046。

## 修正后最终摘要（judgement mean + BT）

| 臂 | test record | Δ vs baseline | 95% CI |
|---|---:|---:|---|
| H4c a20d window24 (valid mean, BT) | **0.576543** | — | — |
| D256 ep8 | 0.579139 | +0.002605 | [+0.000845, +0.004408] |
| S256-G ep2 | 0.576680 | +0.000137 | [−0.001569, +0.001856] |
| S256-L ep1 | 0.576176 | −0.000349 | [−0.002142, +0.001489] |
| S512-G ep0 | 0.579826 | +0.003300 | [+0.001388, +0.005197] |
| S512-L ep2 | **0.569997** | **−0.006565** | **[−0.008294, −0.004829]** |

- 300–500 s 子组：S512-L **0.544679** vs baseline 0.578719（−0.034026 [−0.039202, −0.028739]）；S256-G 0.568413（−0.010321）。
- single-segment/full-retained 子组：S512-L 0.574884 vs 0.581069（−0.006207 [−0.007980, −0.004351]）；S256-G 持平。
- S256-G global BT 0.586782，比修正后的 mean 差 +0.0101；旧“global 最好”是池化 bug 造成的。
- 完整表、双池化 baseline、clean-val 与限制见 [results_v2](full_chart_pretrain_linear_probe_results_v2.md)。

## 结论（修正后）

- 修正 judgement 坐标后，**S512-L 的 judgement mean + BT 超过 clean H4c window24 baseline 0.0066（CI 排除 0）**；S256-G/L 持平；D256 略差。
- 旧结论“full-chart 不具竞争力、只有 global 能用”**作废**；它是 mean 读出被压到段最后一个 token 造成的。
- S512-L 没有 global feedback，mean 读出只经过 local ±128 注意力，因此它的增益更可能来自整谱预训练/512 宽度/连续 PE，而不是长距离交互；native global 仍更差。
- 单 seed、S 臂 early stop 不一致；S512-L 需要第二 seed 或 matched-init 实验确认。

## 附：D256 epoch00 的早期 probe

- 用 epoch00 embedding 做过一次 sanity：Gaussian mean head test record 0.6372 / pair 0.6372。
- 这只说明 1 epoch 远未到 best；最终以 best.pt 的 postprocess 为准。
