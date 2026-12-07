# s 的语义检验：它是不是 stamina？

**结论：不是。** 在 fixed180_a995 的 test 上，玩家投票的 `streams/stamina` / `jumps/stamina` 谱，其 `s_i` 均值并不更高；控制难度/长度后反而略低。`s` 的实际作用更像是**局部难度 d 的校正项**（与同 core 的 d 负相关 −0.46），而不是耐力/前缀疲劳项。

检验对象：S 臂的 `s_i = w_s^T z_i`，`z_i = U([0,i])`，无 clip，未加 softplus。数据来自云端 dump（`scripts/dump_prefix_scores.py`），逐 core 存 `d_i, s_i, t_ms, n`。

---

## 1. 数据

- tag：`data/processed/chart_user_tags_1k.parquet`（玩家投票 tag，6,438 张谱有 tag，1,341 张带 stamina tag）。
- 耐力相关 tag：`streams/stamina`（tag_id 28/128/129 同名去重后合并）与 `jumps/stamina`（133）。
- 覆盖：fixed180 train 768 张、val 100 张、test **191 / 1362** 张带 stamina tag；test 有 686/1362 张至少有一个 tag。
- tag 票数中位数 3、最大 390，不是“单人标注”。

## 2. 水平：stamina 谱的 mean_i s_i 更高吗？

```
raw      : mean(s_mean | stamina) - mean(s_mean | rest)
adj      : 对 d_mean, d_std, log n_cores, star, bpm 回归后的残差差（单位：s_mean 的 sd）
matched  : 在 (d_mean, log n_cores, star) 上最近邻匹配（有放回）后的配对差
```

| split | n_tag | raw Δs | raw 95% CI | adj (sd) | adj 95% CI | matched Δ | matched 95% CI |
|---|---:|---:|---|---:|---|---:|---|
| train | 768 | +0.094 | [+0.077, +0.111] | **−0.174** | [−0.236, −0.113] | +0.019 | [−0.000, +0.039] |
| val | 100 | +0.069 | [+0.029, +0.111] | **−0.221** | [−0.378, −0.063] | +0.036 | [−0.020, +0.091] |
| test | 191 | +0.014 | [−0.021, +0.051] | **−0.136** | [−0.270, −0.002] | −0.024 | [−0.064, +0.016] |

- 原始差在 train/val 略正，但**匹配掉长度和难度后归零**（+0.02 / +0.04 / −0.02），说明原始正差全部来自“stamina 谱更长更难”。
- 控制协变量后系数**稳定为负**（−0.14 ~ −0.22 sd，CI 不含 0）。即在同样难度、同样长度下，stamina 谱的 s 略低。
- val 上 adj 更负，是因为 val 的 stamina 谱集中在高 star 长谱；与 test 方向一致。

## 3. 抬升：s 有把 stamina 谱的谱面分推高吗？

`peak_lift = max_i(d_i+s_i) - max_i d_i`，即 s 对谱面分（阈值池化）的实际贡献；以及把 x_S 与 x_E2 各自标准化后的位移。

| 量 | stamina | rest | 单侧 p（greater） |
|---|---:|---:|---:|
| peak_lift | 0.067 | 0.215 | 0.973 |
| s_half_delta（后半−前半） | 0.136 | 0.146 | 0.574 |
| s_slope_t（对归一化时间斜率） | 0.289 | 0.299 | 0.546 |
| corr(s_i, t) 谱内 | 0.101 | 0.098 | 0.366 |
| 标准化 x_S − x_E2 位移 | −0.071 | +0.012 | 1.000 |

- s 对 stamina 谱的**峰值抬升反而更小**（0.067 vs 0.215）。
- 相对 E2，加入 s 后 stamina 谱的分数**略微下移**（−0.082 sd，单侧 p≈1.0）。
- 注意 x_S 与 x_E2 有全局尺度差（test sd 1.84 vs 1.53，均值差约 1.2），必须标准化后才能比较；两者相关 0.977。

## 4. 谱形：stamina 谱的 s 曲线更陡/更晚吗？

test 上按谱内位置十分位取均值（`s` 减去该谱均值，只比形状）：

| 分位 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stamina | −0.232 | −0.137 | −0.058 | +0.077 | +0.059 | +0.102 | +0.082 | +0.040 | −0.007 | +0.076 |
| rest | −0.268 | −0.150 | −0.064 | +0.013 | +0.090 | +0.082 | +0.093 | +0.078 | +0.040 | +0.088 |

两条曲线在 CI 内重合。**所有谱（不只是 stamina）都有同一个形状**：开头低、约 40% 处到位、之后平台。这个 ramp 是相对位置（占谱长比例）而不是绝对时间——短谱(20–90s)、中谱(90–160s)、长谱(160–400s) 按绝对秒对齐时曲线不重合，按“占谱长比例”对齐时才重合。

## 5. 自然实验：同 set 的 rate-up

mania 里 `1.1x–1.4x` 升速版是“同样 pattern、更高 BPM”的耐力操作，比 tag 更干净。在同一个 beatmapset 内比较（控制 star/bpm 后的 s 残差）：

| split | 多版本 set 数 | 组内 corr(star, resid s_mean) 均值 | 组内斜率（每 +1 star） |
|---|---:|---:|---:|
| train | 3,425 | −0.144 | −0.030 |
| test | 168 | −0.212 | −0.054 |

**升速版不仅没有更高的 s，反而更低。** 这与“s = 耐力”相反，与“s 抵消 d 的尖峰”一致（升速版 d 更极端）。

## 6. 极端例子：beatmapsets/1098451

`Daichi ni Saku Senritsu` / senya / [Crz]Rachel，4 个 rate 版本 + 原版，4.5 分钟连续 stream。cohort 里进了 test 的两张：

| beatmap | version | star | bpm | secs | s_mean | s_mean 分位 | s_slope_t | slope 分位 | peak_lift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2295003 | Impossible 1.1x | 6.31 | 132 | 246 | **0.973** | p91 | 0.838 | p86 | 1.508 |
| 2295007 | Impossible | 5.83 | 120 | 271 | 0.649 | p55 | 0.613 | p75 | 0.824 |

- 1.1x 的 `s_mean` 确实偏高（p91），s 在 4 分钟里从约 +0.6 升到 +1.4；但 1.0x 只有 p55。
- 两张图的 s 曲线都**在整个谱长上持续上升**，没有在 40% 处平台化——这是它们和平均水平最不一样的地方（p86/p75）。
- 但这不是 stamina 特有：test 里 slope 最高的谱大多是 rate-up（`Hell 1.35x`、`escapist 1.2x`、`Kuro 1.15x`、`GOT TASADAE x1.2` …），且 1.1x 的 `peak_lift` 虽高，仍有多张普通谱更高。
- 单个极端例子不能支撑语义；它只说明 s 能表达“越往后越难”的形状，而这个形状并不绑定 stamina。

![stamina tag 检验](../results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1_cloud/stamina_tags/stamina_tags.png)

## 7. 那 s 到底是什么

test 每张谱做 `s_i ~ 1 + t + d_i`（谱内）：

| 量 | 中位数 |
|---|---:|
| R² | 0.273 |
| 位置系数 b_pos | +0.475 |
| d 系数 b_d | −0.312 |
| corr(s_i, d_i) | **−0.464** |
| corr(s_i, d_i − rolling5(d)_i) | −0.317 |

- **s 与同 core 的 d 强负相关**（lag 0 最强：−0.465；lag ±1 只有 −0.15 ~ −0.19，排除错位）。它把 d 的短时尖峰拉回去。
- 所以 `d+s` 更像“**d 经过前缀上下文重新校准**”：保留持续难段、压掉瞬间尖峰，再叠一个轻微的“越往后越高”的相对位置 ramp 和一个谱级 offset。
- 这解释了 S 为什么优于 DS：单头 ds 必须用一个方向同时做“局部难度”和“局部校准”，而 S 把局部锚点固定住，只学修正量。
- 也解释了 shuffle 后增益消失：s 的相对位置/对齐信息被破坏后，剩下的只是谱级分布。

## 8. 限制

1. **线性读出**：s 是冻结 U 的线性探针。零结果说明“U 的线性方向里没有 stamina”，不等于数据里没有耐力效应，也不等于 fine-tune 后的 U 学不到。
2. **tag 噪声**：stamina tag 覆盖率约 14%（191/1362），票数中位数 3；但 191 张的检验功效已足以排除 > +0.16 sd 的正效应（adj 的 95% CI 上界 −0.002）。
3. **s 的谱级水平本来就不太可辨识**：阈值池化只看 max，谱级 offset 与 β 有 trade-off；所以第 2、3 节同时看了 peak_lift 和标准化 x 位移，结论一致。
4. **单 seed**：与主结果同一套权重。

## 9. 复现

```bash
# 云端：逐 core dump d_i / s_i
python scripts/dump_prefix_scores.py \
  --w-s results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/prefix_s/w_s.npy \
  --w-d results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/w_e2.npy \
  --out  results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/prefix_s/cores
# 本地：tag / 形状 / 例子
python scripts/analyze_stamina_tags.py
```

产物：`results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1_cloud/stamina_tags/{stamina_tags.json,stamina_tags.png,within_chart.parquet}`，逐 core 分数在 `.../prefix_s/cores/cores_{split}.parquet`。

## 10. 一句话

**s 不是 stamina：stamina tag 谱的 s 均值在控制难度/长度后不升反降（−0.14 sd，test），谱形与全体一致，升速版自然实验方向相反；s 实际是 d 的谱内校正项（corr(s,d)=−0.46，加一个相对位置 ramp）。**
