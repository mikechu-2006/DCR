# 读出头方差：8 头、选头规则与固定隐藏层凸读出（草案，待确认）

2026-12-07 · 起因：L128 ep05 的 B 头重训 3 次，test record 0.560556 / 0.545030 / 0.551766（差 0.01553），
test-β 事后诊断仍有 0.01444；相对 0.002 的实用尺度和 E1a pilot 的 −0.0074，这个方差本身就可能主导结论。
本文只描述方案与预注册；数字为已有分数的回放，8 起点与固定特征对照尚未运行。

关联：[半径后续实验计划](2026-12-06_radius_followup_experiments.md) · [半径结果 §13/§16](../s512l_attention_radius_results.md) ·
[读出方法与运行记录](../full_chart_readout_residual_methods_and_runs.md) · [读出结果](../full_chart_readout_residual_results.md)

## 0. 预分析（只回放已有分数，无新训练）

数据：`matrix_ep05`（lenovo `diag/matrix_ep05`；本地副本 12 MB），L128 ep05 冻结 encoder，B 头 seed 0/1/2。
配对与 β 口径同矩阵：train 2,000,000 pairs（seed 0），val/test 全量；β 在 val 拟合后冻结 test。

| 头 | best_ep | val record | test record（val-β） | test record（test-β oracle） | β_val | β_test |
|---|---:|---:|---:|---:|---:|---:|
| A（线性，确定性） | — | 0.572332 | 0.559890 | — | 0.9033 | — |
| B s0 | 8 | 0.562433 | 0.560556 | 0.559199 | 0.7026 | 0.6235 |
| B s1 | 9 | 0.564251 | 0.545030 | 0.544754 | 0.7266 | 0.6889 |
| B s2 | 6 | 0.565063 | 0.551766 | 0.551095 | 0.7063 | 0.6497 |
| B 三等权平均 | — | 0.560276 | 0.549036 | — | 0.7364 | — |

回放确认用户数字；另外：
- 单头 test record 均值 0.552451、**SD 0.006357**；两两平均的 test record SD 0.003662（`np.mean` 全部 C(3,2)）；三等权平均 0.549036（优于 2/3 的单个头，但仍不如最好的 s1）。
- 三个头 test 分数 Spearman 0.9850–0.9873、Pearson 0.99；逐谱标准化后头间差的标准差均值只有 0.071（p95 0.152）→ **排序高度接近**，0.0155 的 NLL 差是许多 pair 上小系统性偏移累积出来的，不是少数谱面翻转。
- **val 与 test 的头排序在 3 头上完全反着**：s0 val 最好（0.5624）但 test 最差（0.5606）；s1 val 最差（0.5643）但 test 最好（0.5450）。这说明 val 选头在本样本里不可靠（n=3 不足以估计，但方向值得 8 头复核）。
- s0 甚至比线性 A 更差（0.560556 vs 0.559890）→ 单头读出不只是“波动”，有的头根本没把非线性残差学对。
- L512 ep05 对照（同矩阵）：A test 0.560276；B 三头 test 0.542617 / 0.546231 / 0.547107（SD 0.0024），三等权平均 **0.542487**。
  E1a 的 seed0 pilot Δ = L512−L128 = **−0.006549**。请注意 L128 侧三头 spread 0.0155、L512 侧只有 0.0045：pilot 的负向可能部分来自 L128 的读出头抽样（s1 恰好很好），这正是本方案要检验的。

结论：头方差（单头 SD ~0.006，头间极差 0.0155）与待测半径效应（0.0065）同量级甚至更大；在把 3 头集成当作“读出”的现有口径下，任何 ±0.002 量级的比较都可能被读出头抽样主导。

## 1. 共同固定量（两实验共享）

- encoder：冻结 L128 ep05（后续镜像 L512 ep05；更后面可按需扩到 3 个预训练 seed）。
- 特征：缓存的整谱向量 `z`（判定加权均值，L2 + train z-score）；多段谱按原口径。A 固定为 `matrix_ep05` 里 l128/ep05 的 `w_A`（λ=1e-3，test 0.559890）。
- B 头公式：`s = w_A·ẑ + f(ẑ)`，`f: 512→128→GELU→1`，末层零初始化；训练 use `fit_core_readout.pair_arrays` 的同款 pairs、AdamW lr=1e-3/wd=1e-4、8192 pairs/step、≤40 epoch、val record 早停 patience 6、clip 1.0、cosine。
- 校准：每个头/每个集成先在 val 上拟合 β，再冻结到 test；主指标 test record NLL。
- 统计：player_id_base 聚类配对 bootstrap 2000；涉及多读出头时再加一层“按头重采样”的层级 bootstrap（见 2.3）。
- 只使用缓存向量，不重抽 token、不重跑预训练。

## 2. 实验 A：L128 ep05 补到 8 个头 + 预注册选头规则

### 2.1 头与起点
- seeds **0,1,2,3,4,5,6,7**（0–2 与现有矩阵完全相同，3–7 新增；`--seeds 0,...,7` 即可，canonical init 由 `build_canonical_states` 决定）。
- 每个头的 seed 同时改变（i）初始化（`torch.manual_seed(seed)` 建 MLP）与（ii）每轮 pair 打乱顺序（`np.random.default_rng(seed)`）——与现有矩阵一致。**init/order 的分解另做（2.4）**。

### 2.2 预注册的三种聚合规则（先写再跑）
- R1：8 头等权平均；
- R2：val record 前 3 头等权平均；
- R3：val record 第 1 名单头。
统一做法：先在逐谱分数上平均（或取单头），再用 val 拟合该组合自己的 β，冻结到 test。
选头依据 = 全 val（与早停同一份 val）上的 record NLL；同时报告“共同 β 选头”敏感性（用 A 的 β 或 s0 的 β 给所有头算 val record，避免 β 拟合噪声进入选择）。

### 2.3 预注册分析（全部报告，不挑）
1. 每头 test record（val-β）与 test-β oracle 对照；best_ep 分布与 val 曲线。
2. **ensemble-size 曲线**：所有 C(8,k)、k=1..8 子集的集成 test record 的均值/SD/min/max，与 3 头（现有）对比；用 1/√k 拟合估计 8 头的剩余抽样噪声。
3. **三头子集稳定性**：56 个三头子集各自的 test record（SD、极差）；8 头等权是否落在三头子集分布的中心。
4. **val–test 头排序**：8 个头的 val record 与 test record 的 Spearman；选择 regret = R2/R3 的 test − R1 的 test。若 R3 明显差于 R1（>0.002），后续放弃 val 选头。
5. **头间一致性**：两两 test Spearman、逐谱标准化差的 SD、按谱长/玩家簇分层看差异集中在哪里（回答“差在哪”）。
6. **层级 bootstrap**：玩家簇 × 读出头两层重采样，给出 8 头等权 test record 的 CI，并报告“固定 3 头条件 CI”与“含头抽样 CI”的差距。
7. 复现检查：seeds 0–2 的各头分数应与 `matrix_ep05` 现有 parquet 一致（≤1e-6）。

### 2.4 头方差分解（建议加做，16 次训练）
- D_init：固定 pair 打乱 seed = 0，变化 init seed 0..7（只测初始化方差）；
- D_order：固定 init seed = 0，变化 shuffle seed 0..7（只测训练顺序方差）；
- 对比 `SD(test)` 与 ensemble-size 曲线，给“0.0155 里 init 占多少、order 占多少”的定量答案。
实现：给 `fit_radius_readout_matrix.py` 加两个参数 `--fixed-init-seed` / `--fixed-pair-seed`（默认 None = 现有行为；canonical states 需要把 fixed init seed 纳入）。

### 2.5 判定门（草案，等确认）
- H1（收敛）：8 头等权 test ≤ 3 头 0.549036，且三头子集 SD ≤ 0.002（实用尺度）；
- H2（选头）：val-top1/top3 相对等权 8 的 regret 若 >0.002，则正式弃用 val 选头；
- H3（可用性）：8 头等权的层级 bootstrap CI 半宽 ≤0.002 → 后续半径比较可用该读出；否则需更多头/固定特征读出；
- 全部结果（含 H 不成立）都写进结果文档。
## 3. 实验 B：固定隐藏层 + 只拟合最后一层（凸读出对照）

### 3.1 模型
- 固定隐藏特征：`Φ(ẑ) = GELU(W₁ ẑ + b₁)`，W₁∈R^{128×512}、b₁∈R^{128} **不训练**；来源见 3.2。
- 分数：`s = w_A·ẑ + w₂·Φ(ẑ) + b₂`；A 固定，只拟合 w₂,b₂。
- 目标：与 B 相同的 record 加权 BT + L2（λ 只加在 w₂ 上，b₂ 不加）；全批量 L-BFGS；λ∈{1e-4,1e-3,1e-2} 在 val record 上选，β 在 val 拟合后冻结 test。
  优化是凸的：同一组特征下没有“起点/顺序”方差，重复拟合应到同一解（作为数值检查）。
- 实现：features 按 train 统计量标准化以改善条件数；用稀疏 pair 差分矩阵（R: 2M×12,964）算 u=R@s 与梯度，避免 2M×特征 的大数组。

### 3.2 变体（全部在 L128 ep05）
- B0（主）：一个固定随机隐藏层，canonical init seed 0。
- B1：8 个固定随机隐藏层（seed 0..7）分别拟合最后一层 → 特征图本身的敏感度（SD 是多少）。
- B2（上界参照）：取一个训好的 B 头（s1，test 0.545030），冻结它的 W₁,b₁，只重拟合最后一层 → 与原始头对比，分离“优化/早停噪声”与“特征质量”。
- B3：宽度 512 的固定随机隐藏层（单 draw）→ 容量敏感性。
- B4：二次特征对照，在当前协议下重跑：`[ẑ, ẑ²]` 自由线性 BT，以及固定 A 后的 `ẑ²` 残差线性 BT。
  旧 checkpoint 的参照：线性 0.569123 → 二次 0.557564（B 0.546739）；本轮 A 的 test 是 0.559890，所以二次项在本轮的参照点需要重算。

### 3.3 分析与判定（草案）
- 主要比较：B0 test record vs A（0.559890）vs 3 头（0.549036）vs 8 头（待跑）；
- **决策规则**：若 B0/B1 的 test 与 8 头等权的差 ≤0.002，则改用固定特征凸读出（无头方差）作为后续标准读出；若差 >0.002，则隐藏层训练有实质贡献，保留多头集成；
- 若 B2（冻结训练好的特征重拟合末层）≈原始头（差 ≤0.001），说明头方差主要不是末层优化/早停，而是**特征本身**；若 B2 明显更好，则末层优化也可改进；
- 全部报告 train/val/test、所选 λ、跨 draw 的 SD。

## 4. 镜像到 L512 ep05 与 E1a 复核

- **Phase 2a（先做）**：同一 pretraining seed（seed 0），L512 ep05 用与 L128 **完全相同**的 8 个 head seed、同一聚合规则 R1/R2/R3、同一固定特征对照（B0/B1 各 8 draw 可共用特征），报告 L512−L128 的 8 头等权 Δ 及其层级 bootstrap；同时报每头配对的 Δ（seed k vs seed k）与 3 头旧口径（−0.006549）对比。
- **Phase 2b（视 2a 决定）**：若 2a 显示读出头抽样确实改变半径结论，则扩到 E1a 的 3 个 pretraining seed × 2 半径 × 8 头（48 次训练）：重报 G1（3/3 同向、均值 ≤−0.002、CI 上界<0），并把“读出头”作为随机效应纳入 CI。
- **Phase 2c**：L512 上也跑固定特征凸读出（B0/B1），确认“换读出后半径差是否还在”。
- 数据：L512 ep05 的缓存向量在 lenovo `data/newroot/l512/ep05`（与 l128 同级，86 MB）；seed1/2 的 ep05 向量在 HPC `~/DCR/results/s512l_attention_radius_20261205/emb/{l128,l512}/s{1,2}/ep05`（各约 86 MB）。

## 5. 数据、算力与实现

### 5.1 数据就位（全部为缓存，不重抽）
- 从 lenovo 拷到 A6000：`data/newroot/{l128,l512}/ep05`（86 MB ×2）+ `diag/matrix_ep05`（12 MB，含 A/w_A、init_states.pt、feature_stats.npz、现有 B 头）。
- Phase 2b 再从 HPC 拷 s1/s2 ep05（约 4×86 MB）。不需要 GPU 预训练、不需要 HPC 提交配额。

### 5.2 算力（A6000，实测参照：矩阵 9 个 MLP 训练 240 s）
- 实验 A：8 头 × L128 ≈ 3–5 min；分解 16 次 ≈ 10–15 min；分析 <5 min。
- 实验 B：凸拟合单次秒级（GPU/CPU 均可），8 draw × λ 网格 ≈ 10–20 min；B4 二次特征 1024 维更慢，估计 10–30 min。
- Phase 2a：L512 8 头 ≈ 5 min + 凸读出 15 min；Phase 2b 48 次训练 ≈ 1.5–2 h。
- 总计：Phase 1（L128 A+B）≈ 1 h；Phase 2a ≈ 30 min；Phase 2b 视需要再加 ~2 h。

### 5.3 代码
- 复用：`scripts/fit_radius_readout_matrix.py`（`--seeds 0,...,7`、`--arms A,B`；每头 scores/metrics 已落盘；ensemble 只是全 seed 平均，R2/R3 在分析脚本里做）。
- 小补丁：`--fixed-init-seed` / `--fixed-pair-seed`（方差分解）。
- 新脚本：`scripts/fit_fixed_feature_readout.py`（固定 Φ + 凸末层；含 B0–B4）；`scripts/analyze_readout_head_variance.py`（rules、子集曲线、秩相关、层级 bootstrap）。
- 预注册文件：`results/.../headvar_prereg.json`（规则、判定门、分析清单在跑前写死）。

## 6. 待确认问题（按推荐默认值列出）

1. **8 个起点用种子 0–7（含现有 0–2），还是 8 个全新种子？** 推荐 0–7：可直接核对现有三头并复用缓存分数；ensemble 的 8 头包含旧三头。
2. **是否加 init/order 分解**（固定 pair order 变 init ×8；固定 init 变 pair order ×8）？推荐加，否则无法回答“0.0155 里初始化占多少、训练顺序占多少”。
3. **早停是否也算方差源**：是否加一组“固定 10 epoch、不早停”的 8 头对照（只作为稳健性诊断，不替换主协议）？推荐加；并把每 epoch 的 test record 存下来做诊断（不参与选择）。
4. **val 选头的口径**：R2/R3 的 val record 用每个头自己的 val-β（现口径），还是用共同 β（如 A 的 β）选头？推荐：主口径用共同 β（避免 β 拟合噪声进入选择），另报 own-β 敏感性；R2/R3 只做诊断，正式默认是 R1。
5. **固定特征用哪一个/几个隐藏层？** 推荐：主结果 = canonical init seed 0 的 128 维固定层（B0）；B1 用 8 个 draw 报 SD；B3 宽度 512 作容量对照；B2 取 s1 已训练隐藏层冻结后重拟合末层。是否还要“随机正交/高斯特征”作对照？可加，成本低。
6. **固定特征对照的 λ**：λ 在 {1e-4,1e-3,1e-2} 用 val 选，还是固定 λ=1e-3（与 A 同）？推荐 val 选 + 报每个 λ 的表。
7. **镜像范围**：先只做 Phase 2a（seed0，L128 vs L512，同 8 头）还是直接上 Phase 2b（3 个 pretraining seed × 2 半径 × 8 头）？推荐 2a 先行；2b 只有在 2a 显示“读出头抽样改变半径差”时才做（否则 48 次训练可能只是重复噪声）。
8. **判定门阈值**：H1/H2/H3 里的 0.002 是否就按实用尺度；H1 要求“8 头等权 ≤ 3 头且三头子集 SD≤0.002”是否合理，还是改成“8 头等权的层级 CI 半宽 ≤0.002”更直接？
9. **split 表口径的小差异**：`full_chart_readout_residual_methods_and_runs.md` 写 train 13,035 图 / val 1,459 图 / 39,367 行；
   当前 split 表本身是 13,035 / 1,459 / 39,367，但**缓存向量覆盖的是 12,964 / 1,450 / 39,351**（71 张 train、9 张 val 谱没有 .osu/抽取）。是否确认继续用“缓存覆盖的 12,964/1,450/1,357”作为规范集合（与所有现有矩阵一致），并把缺失谱作为已知 0.5% 缺口记录？
10. **跑在哪**：A6000（现成 venv + GPU，需从 lenovo/HPC 拷 0.2–0.7 GB 缓存）还是 lenovo CPU（128 核、允许 48 线程，缓存已在本地）？推荐 A6000（同一环境可复用 E3/E4 的脚本与 venv）。

## 7. 风险与注意事项

- **val 双重使用**：早停与选头都在同一份 val 上做；R2/R3 的 test 评估本身不受污染（test 未参与），但“val 前 3”的选择噪声会让它看起来不稳；这也是为什么把 R1 设为默认、R2/R3 只作诊断。
- **头数仍小**：8 个头对估计头方差仍不精确；层级 bootstrap 是近似，报告时区分“条件在 8 头上的 CI”和“含头抽样的 CI”。
- **B 头训练在 A 的 in-sample train 分数上**：残差头拟合的是 A 的 train 残差，A 的过拟合会进入每个头；这与现有口径一致，但可能放大头间差异，8 头结果解释时保留这一点。
- **A 固定 vs 重新拟合**：A 用矩阵 ep05 的 w_A（λ=1e-3）。若固定特征实验里觉得 A 的 λ 选择也带来偏差，可以补一个 λ 敏感性（成本低）。
- **不要用 test 选头/选 λ**：test 只用于报告；oracle test-β/top-k 仅作事后诊断。

## 8. 追加（用户 2026-12-08 指定）：顺序是否改变 init 方差

用户明确：8-vs-8 顺序对照的目的不是比较平均 NLL，而是检验**“交换 MLP 与 pool 顺序是否会改变不同 MLP 初始之间的方差”**。因此把顺序对照改写成方差对照：

- **假设**：SD8(per-head test record) 在两臂之间不同（方向待测）。
- **设计**：同一 frozen encoder（L128 ep05）、同一 A/pairs、同一 8 个 seed；先做 `D_init`（固定 pair 打乱 seed=0、变化 init 0..7）——这是对 init 方差的直接检验，排除训练顺序噪声；再做 seeds 0..7 的组合方差作 secondary；若需要解释再补 `D_order`。
- **主统计量**：ΔSD = SD8(T) − SD8(P)，玩家簇 bootstrap CI；两臂共享重采样下标；8 头 SD 自身抽样误差 ~±27% 要注明。
- **辅助**：score-space 的逐谱跨头 RMS 偏差、头间平均 Spearman、ensemble-size 曲线、8 头等权平均的 test record 均值差。
- **判定**：CI 不含 0 且 score-space 方向一致 → “顺序改变 init 方差”；否则“在这 8 个 init 下未检测到方差差异”（不写等价证明）。
- **代价**：需从 HPC 旧账号取 l128 ep05 的 epoch04.pt（497 MB）→ A6000，重新抽 token 状态（~20-25 min、18 GB）；token 臂 8 头 D_init 约 50-70 min，pool 臂 <2 min。
- **预注册**：`results/e3_e4/order_variance_prereg.json`。

## 9. 结果（2026-12-08，L128 ep05；全部只训读出、encoder 冻结）

产物：`results/e3_e4/headvar/`（matrix_8h、dec_init、dec_order、fixed_epoch、fixed_epoch10_lr40、order_var_{pool,token}[_comb]、analysis.json、summary.md、order_variance.json/.md、prereg 两份）。

### 9.1 Phase 1：8 头与方差来源

- 8 头等权 test **0.545346**（旧 3 头 0.549036，−0.0037）；SD8 = 0.004985；单头 0.5448–0.5599。
- 规则：R1 0.545346；R2（common-β 选头，seeds 3/4/5）0.544262；R3（common-β，seed 3）0.545677；own-β 选头更差（R3 0.553711）。
- **val–test 头排序 Spearman = −0.476** → val 选头不可靠；默认 R1。
- 8 头等权的条件 CI [0.54133, 0.54926]，两层（players×heads）CI [0.54096, 0.55110] → 头抽样不确定度 ~±0.005。
- 方差分解（**2026-12-08 复核后更正**）：init-only SD 0.005708、order-only SD 0.004632、混合 0.004985（均为 val-best 口径）。发现 `train_mlp_arm` 末尾无条件恢复 val-best 权重，`--patience 99` 仍如此；归档 best_ep<10 表明上一轮“固定 10 epoch”两组实际打分的是 10 轮内 val-best，**“早停不是主因”的判断收回**。修正后的 4 读数（同一轨迹导出 final ep10 与 val-best）见 §9.4。
- 复现：新机 seeds 0/1/2 与旧 matrix_ep05 的 test record 差 −0.00068 / −0.00020 / −0.00006（score 级差异来自 CPU/GPU 数值路径，不作为复现判据）。

### 9.2 Phase 1.5：顺序是否改变 init 方差（用户假设）

- D_init（固定 pair 0、变 init）：SD(P)=0.005765 vs SD(T)=0.001961；**ΔSD = −0.003804 [−0.004358, −0.003209]**；RMS 0.0901→0.0534；Spearman 0.9874→0.9958；8 头等权 test 0.552463→0.543893。
- combined（init+order）：SD 0.005120→0.003488；ΔSD −0.001632 [−0.001971, −0.001285]；等权 0.545451→0.543514。
- **结论：用户假设在 L128 ep05 上成立**——MLP-first（逐 token 非线性后再池化）显著降低 init 方差（约 3 倍），且均值更好；但与 §16 的 L512 ep08 3 头结果方向不一致，尚未跨 encoder 复现。

### 9.3 待决定

1. 是否在 L512 ep08 做 8 头 pool/token 复核（token 缓存已在服务器；约 1.5–2 h）——这是把“token-first 更稳/更好”升级为一般结论的必要一步。
2. 是否把“8 头等权”设为后续读出的默认口径（并在 E1a/E3/E4 的旧比较上标注 3 头/8 头口径差异）；含头抽样 CI ~±0.005，仍不足以支持 ±0.002 的半径比较。
3. 是否把固定 10ep LR 日程作为正式读出协议（需先在 L512 ep08 与其它预训练 seed 上验证；否则只作方差归因）。
4. 固定隐藏层凸读出（计划 §3）尚未跑；若目标是 ±0.002 级别的稳定比较，它是比继续加头更便宜的方向。

### 9.4 跨 encoder 的 8 头方差（补跑，2026-12-08）

同 seeds 0–7、同协议：

| 单元 | SD8 | 8 头等权 test |
|---|---:|---:|
| L128 ep05 | 0.004985 | 0.545346 |
| L512 ep05 | 0.003097 | 0.541433 |
| L128 ep08 | 0.003003 | 0.545187 |
| L512 ep08 | 0.001783 | 0.539834 |

- 同 epoch 下 L512 的方差约为 L128 的 1/2.6–1/2.8（SD 比 1.6–1.7×）；3 头口径的 3.3× 是 n=3 抽样误差。
- 8 头同 seed 重读 seed-0 半径 pilot：ep05 Δ=−0.00394（player CI [−0.00508,−0.00280]，head bootstrap CI [−0.00836,−0.00065]）；ep08 Δ=−0.00537（player CI [−0.00650,−0.00426]，head CI [−0.00768,−0.00284]）。负向仍在但比 3 头小 25–30%；E1a 的三预训练 seed 仍 G1 失败，故不改变 C1 的“未复现”结论。
- 产物：`results/e3_e4/headvar/{sd_compare.json, headboot_both.json, bootstrap_ep05_8h.json, bootstrap_ep08_8h.json, matrix_l512ep05_8h, matrix_l512ep08_8h, matrix_l128ep08_8h}`。

### 9.4 更正：checkpoint 选择 bug 与 4 读数（2026-12-08）

- **确认 bug**：`train_mlp_arm` 结束后恒恢复 val-best；`--patience 99` 只阻止提前终止。旧 “fixed_epoch” / “fixed_epoch10_lr40” 两组 16 个头没有一个用第 10 轮权重（best_ep 均 <10）。`train_loss` 日志亦只取每轮最后一个 batch，已一并修复（新增 `--dump-final-epoch`，日志改为 LR + 固定 10 万 train pairs 的加权 NLL + 整轮 batch 均值 + 最后 batch）。
- **修正后 4 读数（L128 ep05，8 seeds，10 轮训练）**：

| 读数 | SD8 | 单头均值 | 8 头等权 |
|---|---:|---:|---:|
| sched10 / val-best | 0.002433 | 0.548554 | 0.544888 |
| sched10 / final ep10 | 0.002255 | 0.549785 | 0.546722 |
| sched40 / val-best | 0.004996 | 0.549951 | 0.545505 |
| sched40 / final ep10 | 0.002081 | 0.551231 | 0.546593 |

- 主对照（固定 final ep10）：ΔSD = +0.000160 [−0.000076, +0.000395] → **CI 含 0，退火日程本身不改变头方差**。
- val-best 口径：ΔSD = −0.002558 [−0.002845, −0.002267]，与旧观察一致 → 旧“短日程 SD 减半”是 **val-best 选点与长日程的交互**：sched40 内 final−best = −0.002903（按 val 选点把 SD 从 0.0021 放大到 0.0050）；sched10 内约 0。
- 8 头等权：final 口径 Δ=+0.000135（≈0）；val-best 口径 −0.000615（短日程略好）。
- **结论**：不是 lr/wd/初始化参数设错；方差来自 init/pair-order 抽样 + 长/高 LR 日程下 val 选点的选点噪声。要降低读出噪声应固定 checkpoint 规则、增加头数或用固定特征凸读出，而不是继续扫 LR。

### 9.5 ep08 统一 10 seed 读数（sched10 / val-best，2026-12-08）

- 协议：10 MLP seeds 0–9，10 epoch、cosine 日程长度 10、patience 99、val-best；B 与 BD3z、L128 与 L512 共享同 seed 的初始化与 pair 流；预注册 `results/e3_e4/tenseed_sched10_ep08_prereg.json`。
- 单头均值 / SD：L128 B 0.550006 / 0.001933、BD3z 0.548626 / 0.002146；L512 B 0.544323 / 0.001897、BD3z 0.544247 / 0.002610。
- 10 头 ensemble：L128 B 0.545671、BD3z 0.545632；L512 B 0.540711、BD3z 0.539748。
- 对照：B 的 L512−L128 = −0.00496 [−0.00611, −0.00387]（10/10 头负）；BD3z 口径 −0.00588 [−0.00717, −0.00471]；BD3z−B 在 L512 小显著（−0.00096 [−0.00139, −0.00053]），L128 不显著（−0.00004 [−0.00055, +0.00046]）。
- 结论：①短日程 + val-best 把单头 SD 压到 ≈0.002（对比 sched40 的 ≈0.005），但 <0.002 的单头差异仍不可靠；②10 头 ensemble 比单头均值好 ≈0.004，建议作为半径比较的默认口径；③BD3z 不改变半径结论，也不构成稳定增益；④val 选头继续弃用（val–test 头排名 Spearman ≈0–0.36）。
- 产物：`results/e3_e4/headvar/tenseed_sched10_ep08.{json,md}`、`boot/*.json`、逐头 parquet `tenseed_sched10_{l128,l512}ep08/`；脚本 `scripts/run_tenseed_sched10_ep08.sh`、`scripts/analyze_tenseed_sched10_ep08.py`。详见结果文档 §20。

