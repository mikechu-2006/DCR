# 整谱预训练 + 线性读出：池化修正后的结果（v2）

2026-12-04 22:30 · 取代 v1 的 mean/global 结论

## 0. 一句话

修正 judgement_mass 的片段坐标后，**S512-L 的 judgement-weighted mean + BT 头 test record = 0.569997**，比 clean a20d window24 baseline 的 0.576543 好 **−0.006565 [−0.008294, −0.004829]**，配对 bootstrap 95% 区间排除 0。S256-G/L 与 baseline 持平；D256 略差；native global 读出反而比修正后的 mean 差约 0.010。旧结论“mean 很差、只有 global 能用”是池化 bug 造成的。

## 1. 池化 bug

旧 extractor 先把谱裁成 [start_frame, end_frame)，再把整张谱的判定按原坐标写进裁剪后的 token 序列；越界判定被压到最后一个 token。

测试集复算：

| 指标 | 旧 | 修正 |
|---|---:|---:|
| 判定权重落在段最后一个 token | 10.3058% | 0.0591% |
| 受影响的测试谱 | 690 / 1,357 | — |
| 测试段判定质量总和 | 3,590,181 | 3,341,417 |

因此所有 mean 行作废；global 基本不变（1,337/1,357 测试谱是单段，global 不经过逐 token 判定加权）。

## 2. a20d baseline 的真实池化

现有 chart_content_d2v_a20d_full_window24.parquet 实际是 **valid-token mean**，不是 judgement-weighted；按 valid token 数加权可逐位复现（cos=1.000000）。同协议重测：

| 池化 | 头 | test record（full-val β） | test record（clean-val β） |
|---|---|---:|---:|
| valid-token mean | Gaussian | **0.580008** | **0.579681** |
| valid-token mean | BT | **0.576543** | **0.575863** |
| judgement-weighted | Gaussian | 0.586030 | 0.586055 |
| judgement-weighted | BT | 0.584093 | 0.584054 |

主对照用 **valid-token mean + BT = 0.576543**；judgement 池化在 a20d 上反而差 0.006–0.008，不能拿 full-chart 的 judgement mean 去比 0.5800。

## 3. 协议

- 所有臂：fixed180 train 12,964 张谱 / 2,003,285 train pairs；2M sampled pairs；lam=1e-4/1e-3；maxiter 100。
- z-score 只用 train split 表内的图（a20d window store 多出的图不参与）。
- 读出：
  - judgement：chart token 的判定质量加权均值；
  - valid-mean：有效 token 均值；
  - global：S 臂 32 个 global token 的均值。
- 训练头：Gaussian logloss 与 BT rank NLL 各一份；测试都是 BT rank NLL，β 在 val 拟合后冻结；另报 clean-val（334 张未见谱）β。
- 2,000 次 player_id_base paired bootstrap。

## 4. 主表：judgement-weighted mean + BT

| 臂 | test record | Δ vs baseline | 95% CI |
|---|---:|---:|---|
| a20d window24 (valid mean, BT) | **0.576543** | — | — |
| D256 ep8 | 0.579139 | +0.002605 | [+0.000845, +0.004408] |
| S256-G ep2 | 0.576680 | +0.000137 | [−0.001569, +0.001856] |
| S256-L ep1 | 0.576176 | −0.000349 | [−0.002142, +0.001489] |
| S512-G ep0 | 0.579826 | +0.003300 | [+0.001388, +0.005197] |
| S512-L ep2 | **0.569997** | **−0.006565** | **[−0.008294, −0.004829]** |

clean-val β 下：S512-L **0.570153**，S256-L **0.576604**，S256-G **0.577227**，D256 **0.579039**，baseline **0.575863**。

## 5. Gaussian 头（同一 embedding）

| 臂 | test record |
|---|---:|
| a20d window24 (valid mean) | 0.580008 |
| D256 | 0.590102 |
| S256-G | 0.579732 |
| S256-L | 0.581209 |
| S512-G | 0.578873 |
| S512-L | **0.576201** |

- BT 头对 full-chart 明显更好（D256 +0.011，S512-L +0.006）；测试是 BT，主表用 BT。
- Gaussian 下 S512-L 仍好于 baseline 0.0038，方向一致。

## 6. global 读出

| 臂 | global BT | judgement mean BT | 差（global − mean） |
|---|---:|---:|---:|
| S256-G | 0.586782 | 0.576680 | +0.010102 |
| S256-L | 0.604653 | 0.576176 | +0.028477 |
| S512-G | 0.599206 | 0.579826 | +0.019380 |
| S512-L | 0.586710 | 0.569997 | +0.016713 |

- S256-G 的 global 比修正后的 mean 差约 0.010，不是好 0.025。
- S256-L 的 global 更差；global 读出依赖 G 的 feedback，且整体不如 mean。
- 旧“global 远好于 mean”是旧 mean 被压到段尾造成的假象。

## 6b. 子组（judgement mean + BT，β 用 full-val 冻结）

| 子组 | baseline | S256-G | Δ G | S512-L | Δ L |
|---|---:|---:|---:|---:|---:|
| 全体 | 0.576543 | 0.576680 | +0.000137 [−0.001569, +0.001856] | **0.569997** | **−0.006565 [−0.008294, −0.004829]** |
| 至少一张 300–500 s | 0.578719 | 0.568413 | −0.010321 [−0.015020, −0.005408] | **0.544679** | **−0.034026 [−0.039202, −0.028739]** |
| 两张都单段/完整保留 | 0.581069 | 0.581209 | +0.000120 [−0.001592, +0.001800] | **0.574884** | **−0.006207 [−0.007980, −0.004351]** |

- 长谱子组是 S512-L 优势最大的地方（−0.034），不是旧 global 诊断里的“+0.016 更差”。
- single-segment 子组 S512-L 也稳定好 −0.0062；S256-G 基本持平。
- 这说明修正 mean 后，full-chart 的收益主要体现在长谱/整谱上下文；旧 global 的负结果不能代表 mean。

## 7. 解释

1. **修正池化后，full-chart 稀疏模型可以打平/超过 16 s baseline**：S512-L BT 0.5700 vs 0.5765，CI 排除 0；300–500 s 子组 0.5447 vs 0.5787（−0.0340），single-segment 子组 0.5749 vs 0.5811（−0.0062）。
2. **D256 dense 不如同宽度 sparse**：0.5791 vs 0.5767；21k 全注意力没有转化为更好的线性可解码难度。
3. **宽度有帮助，但 S512-G 欠训练**：S512-G 只 3 epoch、best ep0，0.5798；S512-L 5 epoch、best ep2，0.5700。G/L 在 512 的比较不公平。
4. **S512-L 没有 global feedback**：chart token 的 mean 读出只经过 local ±128 注意力，没有跨段通信；它的增益更可能来自“整谱预训练 + 512 宽度 + 连续 PE”，而不是长距离交互。native global 读出又更差，所以目前没有“整谱交互有用”的证据。
5. **BT 头比 Gaussian 稳**：尤其 D256；测试指标本来就是 BT，主表应看 BT。
6. **valid-mean 在 full-chart 上更差**：judgement 加权才对齐 note 位置；a20d 相反，说明池化要跟表示层匹配。

## 8. 旧结果哪些作废

- 旧 §4/§6 所有 mean 行（D256 0.6187、S256-G 0.6148 等）作废。
- 旧“D256 vs S256-G −0.0038”“global vs mean +0.025”需用新表重读；新表 D256 比 S256-G 差 +0.00246，global 比 mean 差 +0.0101。
- 旧“S256-G global 0.5896 只差 baseline 0.0084”仍数值上成立，但它不再是 full-chart 的最好读出；S512-L mean 0.5700 更好。
- 旧“global 反馈有稳定增益”只在 global 读出内部成立（G global 0.5868 vs L global 0.6047）；mean 读出上 G/L 持平甚至 L 略好。

## 9. 限制

- 单 seed；S 臂 early stop 在不同 epoch（S512-L 5 epoch best ep2；S512-G 3 epoch best ep0），宽度/feedback 的因果不能从这一轮完全分离。
- S512-L 的优势需要第二 seed 或 matched-init 实验确认。
- 子组（300–500 s、single-segment/full-retained）尚未用修正分数重跑；global 子组结论可沿用，mean/global 的相对关系需重算。

## 10. 下一步

按用户建议做 matched-init：short-window control 与 full-chart 从同一 a20d checkpoint 起步，用同一整谱 BT 排序目标训练，再比较 record NLL 和 300–500 s 子组。当前结果表明“局部表示 + 正确读出”已经能打平/超过 baseline，下一步才是在同等局部质量下检验跨段通信的增量。
