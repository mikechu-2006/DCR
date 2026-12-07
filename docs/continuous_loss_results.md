# 连续 loss 替换 BT：H4c s1 首轮结果

2026-12-03 · 实验报告 · 对应 `scripts/probe_continuous_loss.py`

> 方法、公式和完整结果见 [gaussian_logloss.md](gaussian_logloss.md)。

> **状态：5-seed 已确认 test 增益和 val 反向都是系统的；test 增益稳健但 split-specific，且部分来自 β 重标定；仍需要第二 split（s2/s3 或 fixed180）确认。**

## 0. 一句话

把 BT 的符号似然换成连续 loss 差 `y = l_B − l_A`（repo loss，`l = log(1−ACC)`，越高越难）后：

- **threshold + s=E2 的 Gaussian 臂** test pair NLL **0.570055 → 0.565979（−0.004076）**，
  player-cluster CI [−0.004709, −0.003441]；record −0.003659，macro −0.001532；lw Spearman 0.5621 → 0.5710。
- Huber 臂 test pair **−0.002454**，CI [−0.002924, −0.001998]。
- **ACC target 臂**（`y = ACC_A − ACC_B`）没有增益：pair +0.000258（CI 含 0），record/macro 更差。
- **但 val NLL 反向**：Gaussian threshold 0.590229 vs E2 基线 0.588663（更差 +0.001566）；
  且在同一 β 下（β=1 或 β_b2），T2 反而比 B2 差约 +0.0055。增益主要在“每个 arm 自己在 val 上重拟合 β”之后出现。
- **5-seed 复现**：t2 test Δpair **−0.004020 ± 0.000241（5/5 seeds）**，但 val **+0.001531（5/5 seeds 更差）**；val 反向不是 seed 噪声。
- 因此：**连续 logloss target 有真实的排序信号（lw Spearman +0.0085），但当前证据还不是干净的胜出，需要第二 split（s2/s3 或 fixed180）和 train-β 的 val 评测。**

---

## 1. 设置

- 数据：H4c P4 s1，core cache 13,575 train / 1,534 val / 1,362 test 图。
- 模型：`d_i = w^T h_i`，`x_C = A(d_i + s_i)`；`A` 为 mean 或 threshold（δ=0.035）。
- `s`：E2 快照（κ=3, τ=10, f_rest=0）；mean 臂 `s=0`。
- 训练 pair：2,001,947 个（从 36.9M 采样），同一 seed 0；val 408,315 pairs，test 3,517,875 comparisons。
- 优化：6 outer rounds + 20 L-BFGS polish；λ=1e-3；初始化 noteweight（obj=0.57984, |w|=2.214）。
- 评测：rank-v1 pair/record/macro NLL；β 在 val 拟合后冻结；test 只读一次。
- 连续 loss：
  - `y_log = loss_B − loss_A`；
  - `y_acc = exp(loss_B) − exp(loss_A) = ACC_A − ACC_B`（越高越难）；
  - 训练时按 `sy = std(y)`、`β_train = sy/std(u0)` 标准化；评测 β 独立在 val 上拟合。
- 运行时间：52,843 s ≈ 14.7 h（单进程 CPU，远端 10.120.16.27）。

---

## 2. 主表（同一 test pair 集，β 在 val 拟合后冻结）

| arm | 聚合 | loss | target | val NLL | test pair NLL | record | macro | lw Spearman | β(test) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| b0 | mean | BT | sign | 0.597542 | 0.576101 | 0.581431 | 0.595558 | 0.5541 | 0.988 |
| t0 | mean | Gaussian | logloss | 0.591155 | **0.568987** | 0.574399 | 0.589855 | 0.5663 | 1.937 |
| t0h | mean | Huber | logloss | 0.594081 | 0.571833 | 0.577224 | 0.591679 | 0.5623 | 1.837 |
| b2 | threshold | BT | sign | 0.588663 | 0.570055 | 0.575832 | 0.592576 | 0.5621 | 1.005 |
| t2 | threshold | Gaussian | logloss | 0.590229 | **0.565979** | **0.572283** | 0.591171 | **0.5710** | 1.522 |
| t2h | threshold | Huber | logloss | 0.590810 | 0.567602 | 0.573520 | **0.590115** | 0.5695 | 1.478 |
| t2a | threshold | Gaussian | ACC | 0.592312 | 0.570313 | 0.576845 | 0.596109 | 0.5645 | 1.716 |

B2 复现 E2：test pair **0.570055 vs 仓库 0.570041**（差 1.4e-5），val 0.588663 vs 0.588652。

---

## 3. 配对 delta（vs B2，test，player-cluster bootstrap 2000 次）

| arm | pair ΔNLL | 95% CI | record Δ | macro Δ | 结论 |
|---|---:|---|---:|---:|---|
| b0 | +0.006046 | [+0.005088, +0.006980] | +0.005842 | +0.002974 | mean 更差 |
| t0 | −0.001068 | [−0.001921, −0.000188] | −0.001024 | −0.002622 | mean 连续略好 |
| t0h | +0.001777 | [+0.000906, +0.002655] | +0.001622 | −0.000935 | mean Huber 不优 |
| **t2** | **−0.004076** | **[−0.004709, −0.003441]** | **−0.003659** | **−0.001532** | threshold 连续最好 |
| t2h | −0.002454 | [−0.002924, −0.001998] | −0.002501 | −0.002741 | Huber 稳健，pair 略逊 |
| t2a | +0.000258 | [−0.000762, +0.001310] | +0.001783 | +0.004382 | ACC target 无效/更差 |

---

## 4. 关键 caveat：val 反向 + β 重标定

### 4.1 val NLL

| arm | val NLL | vs B2 val |
|---|---:|---:|
| b2 | 0.588663 | — |
| t2 | 0.590229 | **+0.001566（更差）** |
| t2h | 0.590810 | +0.002147（更差） |
| t2a | 0.592312 | +0.003649（更差） |
| t0 | 0.591155 | 比 b0 好 −0.006387 |

所以 **test 上的 t2 增益没有在 val 上复现**；只有 mean 臂 t0 在 val/test 同向。多 seed 已在 §6.5 确认：val 反向是 5/5 seeds 的系统现象，不是单 seed 噪声；当前仍只有单 split，不能排除 split-specific。

### 4.2 同一 β 下的 test NLL

| arm | 自己的 β | own-β NLL | β=1 NLL | β_b2=1.005 NLL |
|---|---:|---:|---:|---:|
| b2 | 1.005 | 0.570055 | 0.570004 | 0.570055 |
| t2 | 1.522 | **0.565979** | 0.575551 | 0.575327 |
| t2h | 1.478 | 0.567602 | 0.576162 | 0.575948 |
| t0 | 1.937 | 0.568987 | 0.586888 | 0.586618 |
| b0 | 0.988 | 0.576101 | 0.576302 | 0.576394 |

**t2/t0 的增益依赖各自在 val 上重拟合的 β**；在共同尺度 β=1 或 β_b2 下，它们反而更差。官方 rank-v1 协议允许每 arm 在 val 上重拟合 β，所以这个增益是“合法的”，但它同时混合了**排序**和**尺度/校准**：
- 排序：t2 的 lw Spearman 0.5710 vs b2 0.5621（+0.0089），说明排序确实更好；
- 尺度：t2 的原始分数差更压缩，需要 β≈1.52 才能校准；β=1 时 NLL 更差。
- 因此不能只说“连续 loss 更好”；应说“连续 loss 改变了分数分布，在 val-β 重标定后 test NLL 更好，且排序指标更好，但 val 未复现”。

---

## 5. 解读

1. **连续 logloss target 有信号**：t2 在 test pair/record 上稳定改善，lw Spearman 也改善；t0 在 mean 聚合上 val/test 同向改善。说明 `y = l_B − l_A` 的幅度确实比单纯符号多提供信息。
2. **ACC target 不行**：t2a 的 pair 点估计接近 0，record/macro 更差；logloss target 比 ACC target 好。这和“ACC 有界、log(1−ACC) 更接近可加尺度”的直觉一致，但仍需更多证据。
3. **threshold+s 的 t2 有 val/test 反向**：test 改善、val 变差；可能来自 val/test 组成差异（val 更难、每玩家 pair 更少）或 β 校准。不能把它当成稳定增益。
4. **t0 更稳**：mean + Gaussian 在 val/test 都优于 b0，但同样依赖 own-β；在 β=1 下更差，说明尺度效应也存在。
5. **Huber**：t2h 的 pair/record 略逊 t2，但 macro 最好；如果更看重 macro/稳健性，Huber 是一个可选；当前证据不足以区分。

---

## 6. 下一步

1. **第二 split**：在 H4c s2/s3 或 fixed180_a995 上重复 b2/t2/t2h；5-seed 已确认 s1 上的 val 反向是系统的，下一步是换 split 排除 split-specific。
2. **train-β 的 val 评测**：现在 val NLL 是 in-sample β；用 train 拟合 β 再评 val，避免 val 既做校准又做评测。
3. **共同 β 诊断**：所有新实验同时报 own-β、β=1、β_ref 三种 NLL；把“排序收益”和“尺度收益”分开。
4. **mf_dot 清洗**：按上一轮方案，只用 `Δinter = <P_p, D_B−D_A>` 清洗 train target（cross-fit），不要减整个 mf_dot pair 差；加 `t2m` 和 `t2m_shuffle`。
5. **不要用 ACC target 作为主候选**；它当前没有增益。
6. **如果第二 split 仍 val 反向**：把 t2 当作“test-specific / 尺度敏感”的负结果，不进入主线；保留 t0 作为更稳的连续 loss 候选。

---

## 6.5 多 seed 确认（5 seeds，HPC array）

25 个独立 1-CPU array 任务（5 arms × seeds 0–4），同一 H4c s1 split；
每 seed 独立采样 2M train pairs、独立 noteweight 初始化；
每 seed 内按 rank-v1 在 val 拟合 β、test 只读一次；
跨 seed 报 mean ± sd 和“Δ<0 的 seed 数”。

| arm | test pair | record | macro | lw | β | Δpair vs b2 | seeds Δ<0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| b0 | 0.576308 ± 0.000132 | 0.581615 ± 0.000123 | 0.595679 ± 0.000123 | 0.5533 ± 0.0006 | 0.991 ± 0.002 | +0.006083 ± 0.000180 | 0/5 |
| t0 | 0.568969 ± 0.000053 | 0.574371 ± 0.000054 | 0.589834 ± 0.000104 | 0.5665 ± 0.0003 | 1.942 ± 0.005 | −0.001256 ± 0.000229 | 5/5 |
| b2 | 0.570225 ± 0.000210 | 0.576054 ± 0.000236 | 0.592772 ± 0.000158 | 0.5618 ± 0.0006 | 1.006 ± 0.003 | — | — |
| **t2** | **0.566205 ± 0.000185** | **0.572577 ± 0.000227** | 0.591487 ± 0.000321 | **0.5703 ± 0.0006** | 1.522 ± 0.006 | **−0.004020 ± 0.000241** | **5/5** |
| t2h | 0.567466 ± 0.000131 | 0.573366 ± 0.000166 | **0.589906 ± 0.000198** | 0.5697 ± 0.0001 | 1.478 ± 0.005 | −0.002759 ± 0.000236 | 5/5 |

逐 seed Δpair vs b2：

- t2：−0.003779, −0.004066, −0.004408, −0.003972, −0.003877（全部负）
- t2h：−0.002702, −0.002575, −0.003172, −0.002655, −0.002693（全部负）
- t0：−0.001071, −0.001051, −0.001605, −0.001350, −0.001204（全部负）

**val 也稳定反向**（来自各 run 的 `continuous_loss.json`）：

| arm | val mean ± sd | vs b2 val |
|---|---:|---:|
| b2 | 0.588797 ± 0.000198 | — |
| t2 | 0.590328 ± 0.000368 | +0.001531（5/5 更差） |
| t2h | 0.591013 ± 0.000260 | +0.002216（5/5 更差） |
| t0 | 0.591138 ± 0.000183 | +0.002341（vs b2） |
| b0 | 0.597418 ± 0.000136 | +0.008621（vs b2） |

读法：

1. **test 增益是系统的**：t2/t2h 在 5/5 seeds 上优于 b2，sd 只有 1–2e-4；不是 seed 噪声。
2. **val 反向也是系统的**：t2/t2h 在 5/5 seeds 上比 b2 差；这不是“某次 split 抽坏了”。
3. 因此 t2 的 test 增益是 **split-specific**：test 喜欢它，val 不喜欢它。若模型选择严格按 val，t2 永远不会被选中。
4. β 仍是 1.52（t2）/1.48（t2h）vs b2 1.006；test 增益仍混合排序和尺度。
5. t0 是唯一在 val/test 都优于 b0 的连续臂，但它仍不如 b2（val +0.0023，test −0.0013）；t0 不是 b2 的替代。
6. record/macro 同向：t2 record −0.003577 ± 0.000286、macro −0.001391 ± 0.000404；t2h record −0.002870 ± 0.000275、macro −0.003159 ± 0.000289（均 vs b2，5 seeds，5/5 为负）。

产物：[results/continuous_loss/ms/](../results/continuous_loss/ms/) 的 `summary.md`、`summary.json`、`s{0..4}/paired.json`、`s{0..4}/metrics.json`；Slurm 脚本 `scripts/slurm/h4c_continuous_loss_ms.slurm`、`h4c_continuous_loss_ms_eval.slurm`；聚合脚本 `scripts/aggregate_continuous_loss_ms.py`。

---

## 7. 产物

- 实验目录：[results/continuous_loss/s1/](../results/continuous_loss/s1/)
  - `continuous_loss.json`：每 arm 的 val/test NLL、β、diag、收敛历史；
  - `metrics.json` / `metrics.csv`：rank-v1 pair/record/macro、β、lw Spearman；
  - `paired.json`：vs B2 的 player-cluster paired delta；
  - `scores_all.parquet`：7 个 arm 的 val+test 分数；
  - `x_<arm>_<agg>_{val,test}.parquet`、`w_<arm>.npy`；
  - `run.log`、`eval.log`、`iterations.jsonl`。
- 多 seed 目录：[results/continuous_loss/ms/](../results/continuous_loss/ms/)
  - `summary.md` / `summary.json`：5 seeds × 5 arms 的 mean±sd；
  - `s0..s4/metrics.json`、`paired.json`：每 seed 的 rank-v1 指标与 vs b2 的 paired delta。
- 脚本：[scripts/probe_continuous_loss.py](../scripts/probe_continuous_loss.py)、[scripts/eval_continuous_loss.py](../scripts/eval_continuous_loss.py)、[scripts/aggregate_continuous_loss_ms.py](../scripts/aggregate_continuous_loss_ms.py)。

---

## 8. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-03 | 首版：7 臂 H4c s1 结果；t2 test −0.004076，但 val 反向、同 β 更差；ACC target 无效；需要第二 split/seed。 |
| 2026-12-03 | 多 seed 确认（5 seeds × 5 arms）：t2 test Δpair −0.004020 ± 0.000241（5/5 负），val +0.001531（5/5 正）；t2h 同向；val 反向是系统的，仍需第二 split。 |

