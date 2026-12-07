# 消融：s 看 [0,i] vs [0,i-1]

**结论：几乎没差。** 把 `s_i` 的输入从 `z_i = U([0,i])` 换成 `z_{i-1} = U([0,i-1])`（即去掉当前 core 那 0.6 s 的窗口），test pair NLL 只差 **+0.00093 [−0.00021, +0.00211]**（不显著），record 差 **−0.00033**（不显著）。但 val 上稳定差 0.004–0.005（显著），in-sample 目标差 0.004。和 shuffle 控制的 +0.0406 相比，这个量级说明：**S 的增益来自“有前缀历史”，不来自“看得见当前这一格”**。

---

## 1. 做法

```
S      : d_i = h_i @ w_e2,           s_i = w_s  @ z_i,     z_i = U([0,i])
S_prev : d_i = h_i @ w_e2,           s_i = w_s' @ z_{i-1}, z_i = U([0,i-1])
```

- 只是信息集换一格：`z_{i-1}` 已经在原 prefix cache 里，新 cache 就是旧 cache 错一行（逐元素验证 max 差 0.002–0.004，等于 fp16 的 2–4 ulp，与 CPU/GPU 同位置重算的差同量级）。提取用 `scripts/extract_prefix_states.py --shift 1`，6 分钟 GPU，其实 `np.concatenate` 也能做。
- 其它全部相同：同一 `w_e2`、同一 fixed180 pairs、同一 active-set BT、δ=0.035、λ=1e-3、2M pairs、6 outer、20 polish、seed 0。
- 首 core 无历史，`z=0 → s=0`（全 cohort 只有 1.5 万行，可忽略）。
- 拟合：train 目标 0.5658 → **0.5592**（S 是 0.5653 → 0.5551），|w| 2.59 vs 2.45。

## 2. test 结果（β 在 val 拟合、冻结）

| 臂 | β | pair NLL | record NLL | macro NLL |
|---|---:|---:|---:|---:|
| **S** | 0.9852 | **0.555850** | 0.556961 | 0.565295 |
| S_prev | 0.8940 | 0.556769 | **0.556639** | **0.564038** |
| DS | 1.0178 | 0.557865 | 0.558842 | 0.567654 |
| E2 | 1.0984 | 0.558438 | 0.559046 | 0.566310 |

配对 bootstrap（`player_id_base` 簇，2000 次，test 839k pairs / 5,536 簇）：

| 对比 | pair Δ [95% CI] | record Δ [95% CI] | macro Δ |
|---|---|---:|---:|
| S_prev − S | +0.00093 [−0.00021, +0.00211] | −0.00033 [−0.00132, +0.00063] | −0.00126 |
| S_prev − DS | +0.00110 [−0.00023, +0.00243] | **+0.00221 [+0.00101, +0.00339]** | — |
| S_prev − E2 | **+0.00170 [+0.00005, +0.00343]** | **+0.00244 [+0.00094, +0.00393]** | — |
| S − DS（对照） | +0.00203 [+0.00067, +0.00333] | **+0.00189 [+0.00080, +0.00298]** | — |

**val 上方向相反**（96k pairs / 6,951 簇）：

| 对比 | pair Δ [95% CI] | record Δ [95% CI] |
|---|---|---|
| S_prev − S | **+0.00427 [+0.00226, +0.00622]** | **+0.00528 [+0.00349, +0.00713]** |

所以：**test 上不显著、val 上显著更差**。S_prev 不是“更好”，只是“几乎一样”，而且优势变小——对 DS 的 pair 优势从 +0.00203（显著）降到 +0.00110（不显著），record 优势还在。

## 3. 为什么几乎没差

| 量 | S | S_prev |
|---|---:|---:|
| 谱面分相关（test, Pearson / Spearman） | — | 0.9907 / 0.9877 |
| 平均 abs(Δx)（x 的 sd=1.84） | — | 0.331 |
| core 级 `corr(s, s_prev)` | — | 0.559（train 0.476） |
| 谱内 `corr(s_·, d)` 中位数 | −0.464 | **−0.287** |
| 谱内 `s` 中心化 profile（十分位） | −0.26 → +0.09 | −0.31 → +0.10 |
| stamina tag 控制后效应（test） | −0.136 sd | −0.094 sd |

- **谱内 s 场其实变了**（corr 只有 0.56），但**谱面分几乎不变**（0.99）——因为分数是阈值池化，取的是 max，平滑的前缀分量决定了它。
- `s_prev` 与 d 的负相关明显变弱（−0.46 → −0.29）：它看不到当前 core 的尖峰，就没法抵消当前尖峰的 d。**但分数几乎不动**，说明“抵消同 core 尖峰”不是 S 增益的主要来源；主要来源是谱级的平滑前缀分量（位置 ramp + 谱级 offset），这些在 `[0,i-1]` 下几乎不变。
- 边界（首 core `s=0`）、位置编码差一格都只影响首尾极小范围。

## 4. 和 shuffle 对照的量级

| 干预 | test pair NLL | 相对 S |
|---|---:|---:|
| S（原样） | 0.555850 | — |
| **s 窗口退一格（[0,i-1]）** | 0.556769 | **+0.0009（n.s.）** |
| s 在谱内随机置换 | 0.596420 | +0.0406 |
| s=0（d-only） | 0.598786 | +0.0429 |

**位置对齐极其重要（+0.04），但“当前这一格”只值 +0.001。** 这与“s 是前缀历史项”一致，与“s 是局部难度项的补充”不一致。

## 5. 怎么用

1. **想要信息集干净，就用 `[0,i-1]`**：这样 `d_i` 只看 core i 的 0.6 s，`s_i` 只看 `0..i-1`，两者输入不重叠，“S 的优势来自 inductive bias 而非信息隔离”这条 caveat 可以去掉。
2. **代价**：test 上 ≤0.002 pair NLL（不显著），val 上 +0.004~0.005。单 seed 下不能说“更好”。
3. **论文里应写成**“s 只需要前缀历史；当前窗口的边际贡献 ≈0”，而不是“s 需要看到 i”。
4. 如果还想进一步压掉信息重叠，可以试 `[0,i-k]`（k=5/10）做曲线，看增益在哪一档开始掉——按现在的结果，掉的斜率会很缓。

## 6. 复现

```bash
python scripts/extract_prefix_states.py --shift 1 --ckpt <best.pt> \
  --out-dir data/processed/h4c_a20d_prefix_states_prev --splits train,val,test --device cuda
python scripts/probe_stamina_prefix.py --mode s \
  --prefix-cache data/processed/h4c_a20d_prefix_states_prev --w-d <w_e2.npy> \
  --out-dir results/.../s1/prefix_s_prev
python scripts/dump_prefix_scores.py --prefix-cache ..._prev \
  --w-s .../prefix_s_prev/w_s.npy --w-d .../w_e2.npy --out .../prefix_s_prev/cores
```

产物：`s1/prefix_s_prev/{w_s.npy,metrics_s.json,x_s_{val,test}.parquet,cores/}`、`eval_s_prev.json`、`paired_S_vs_Sprev.json`、`paired_Sprev_vs_DS_E2.json`。

## 7. 一句话

**把 s 的窗口从 `[0,i]` 退到 `[0,i-1]`，test pair NLL 只 +0.0009（不显著）、谱面分相关 0.99；S 的增益来自前缀历史而非当前 core，去掉信息重叠几乎免费，但 val 上会稳定差 0.004–0.005，不能声称更好。**
