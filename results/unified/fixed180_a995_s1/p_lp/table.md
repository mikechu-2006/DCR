# Frozen a20d 窗口线性头 + Lp 聚合（fixed180，p 由 val 选择）

2026-12-03 · CPU only（未用 GPU）

> **方法修正**：上一版用 test 指标选 p（p=6），已作废并归档到
> p_lp/archive_test_selected/。本版 **p 只在 val 上选择**，test 只报一次最终结果。

## 数据与模型

用已缓存窗口向量（未重新抽）：

- data/processed/h4c_a20d_window_vectors/{train,val,test}.parquet：frozen a20d 预训练，16 s 窗口，512-d 有效帧均值；
- data/processed/h4c_a20d_window_notes.parquet：每窗口判定数 n_notes。

覆盖：train 12,952 图 / 127,441 窗口 / 9,146,481 pairs；val 1,449 / 14,318 / 96,097；test 1,357 / 15,668 / 838,959。

u_{m,w}=l2(h_{m,w})；s_{m,w}=w^T u_{m,w}；b=-min_train s；d_{m,w}=max(s+b,0)；
d_m=(sum_w p_w d_{m,w}^p / sum_w p_w)^{1/p}。

- 线性头 w 在 train 上拟合 BT NLL + L2=1e-3；p=1 凸解，p>1 Adam 多初值；
- ext5 栈在 val 上拟合，test 冻结；test 不参与任何选择。

## val 选择（不碰 test）

D_val：β 在 **train** 上拟合，在 val 上评估 record NLL。
ext5_val：把 val 按 player_id_base 分成两半，一半拟合 ext5 栈 + β，另一半评估；两折平均（held-out val）。

| p | D val record | ext5 held-out val record |
|---:|---:|---:|
| 1 | 0.586466 | 0.565676 |
| 2 | 0.583649 | 0.564753 |
| 3 | 0.582295 | 0.564111 |
| 4 | 0.581655 | 0.563797 |
| 5 | 0.581322 | 0.563636 |
| 6 | 0.581145 | 0.563550 |
| **8** | **0.581061** | **0.563537** |
| 10 | 0.581162 | 0.563629 |
| 20 | 0.581978 | 0.564052 |

**val 选择结果：p=8**（D 和 ext5 held-out val 都选 p=8）。p=4–10 是平台；p=20 优化不稳。

## 最终 test（只报选中 p=8 一次）

| method | record NLL | pair NLL | macro NLL | β(record) |
|---|---:|---:|---:|---:|
| D p=8 | 0.566004 | 0.564814 | 0.573357 | 1.2555 |
| **D_ext5 p=8** | **0.544821** | 0.545062 | 0.552633 | 1.0359 |

ext5 − D = **−0.02118**，95% CI **[−0.03053, −0.01214]**。

参考（非本实验选择）：

- 旧 pretrained-probe（pooling 后 L2，24w）：D 0.600689 / ext5 0.562608；
- frozen D_ext5 1M：D 0.561534 / ext5 0.535823；
- **frozen D_ext5 300k：D 0.550737 / ext5 0.531720（仍是当前最佳 ext5）**。

注：test 上 p=6 的 ext5=0.544732 比 p=8 的 0.544821 低 0.00009，但 p=6 是用 test 选出来的，**不作为选择依据**；按 val 选 p=8。

## 归档

- p_lp/archive_test_selected/table_test_selected.md：作废的 test-selected 表
- p_lp/archive_test_selected/test_sweep_all_p.csv：所有 p 的 test 记录（仅归档，不用于选择）
- p_lp/archive_test_selected/summary_test_selected.json：作废汇总
- p_lp/final_test_p8/：最终 p=8 的 test 评测文件
- p_lp/val_selection.json：val 选择原始数值

## Caveats

- val 的玩家与 train 重叠（fixed180 val 是 train players）；所以 val 仍不是 cold-player 估计，只用于选择 p。
- ext5 held-out val 的分半是按 player_id_base 划分；栈在两折上分别重拟合，β 也在拟合折上拟合。
- p>1 非凸，p=20 的 Adam 未收敛好；p=4–10 平台内差异很小。
- 单 seed；窗口向量来自 H4c s1 的 a20d cache，fixed180 是子集。