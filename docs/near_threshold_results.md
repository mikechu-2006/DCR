# Near-threshold / 非对称 δ / δ 退火：H4c s1 首轮结果

2026-12-03 · 状态：first pass；主臂 3 seeds，asym/anneal/placebo 为 seed 0

> 设计来源：[2026-12-02_local_difficulty_anchor_plan.md](plans/2026-12-02_local_difficulty_anchor_plan.md)
> 数据与诊断：[local_difficulty_diagnostics.md](local_difficulty_diagnostics.md)

## 0. 一句话

首轮没有看到 chart NLL 收益。near_sq 在 3/3 seeds 上更差；near_lin 中性，但把 dead rate 降了约 0.09、borderline dead 升了约 0.02；asym a=3 显著更差；线性/指数退火中性或略差；从 E2 热启动的 placebo 反而略好，说明这些小差异更像通用微调，而不是机制本身。

## 1. Setup

- H4c P4 s1，core cache 30-token core + 12 halo；
- train 13,575 图 / 3,296,048 cores；val 1,534 / 372,679；test 1,362 / 394,004；
- 训练对 2,001,947 / 36,904,129；val 408,315；test 3,517,875；
- E2 手写 s 固定（kappa=3, tau=10, f_rest=0），只更新 d；
- 6 个外轮 + 20 步 hard-BT polish；beta 在 val 拟合后冻结；
- 最终打分/验收始终用目标 delta=0.035。

| 臂 | 机制 |
|---|---|
| e0 | s=0，硬阈值 |
| e2 | E2 s，硬阈值 |
| near_sq | E2 + squared near-threshold penalty，margin 0.1，lambda=0.01 |
| near_lin | E2 + linear near-threshold penalty，margin 0.1，lambda=0.01 |
| asym_a3 | E2 + up-update 用 3*delta，修改特征按 1/3 阻尼，无中心化 |
| asym_a3_near | asym_a3 + near_sq |
| anneal | E2 + 线性 delta 0.10 -> 0.035 |
| anneal_near | anneal + near_sq |
| anneal_exp | E2 + 指数 delta 0.10 -> 0.035 |
| near_sq_rand | placebo：随机候选集，from E2 |
| near_sq_shuf | placebo：候选权重打乱，from E2 |

## 2. 主结果

### 2.1 seed 0（同一 3,517,875 test pairs）

| 臂 | test pair NLL | Delta vs E2 | 95% player-cluster CI |
|---|---:|---:|---|
| E2 | 0.570041 | — | — |
| near_sq | 0.570547 | +0.000506 | [+0.000395, +0.000619] |
| near_lin | 0.570146 | +0.000105 | [-0.000263, +0.000481] |
| asym_a3 | 0.571234 | +0.001193 | [+0.000944, +0.001442] |
| asym_a3_near | 0.571003 | +0.000962 | [+0.000737, +0.001170] |
| anneal | 0.570003 | -0.000038 | [-0.000168, +0.000088] |
| anneal_near | 0.569845 | -0.000196 | [-0.000339, -0.000054] |
| anneal_exp | 0.570188 | +0.000147 | [+0.000040, +0.000247] |
| near_sq_rand（placebo, from E2） | 0.569948 | -0.000093 | [-0.000129, -0.000056] |
| near_sq_shuf（placebo, from E2） | 0.569746 | -0.000295 | [-0.000362, -0.000221] |

### 2.2 主臂 3 seeds（e2 / near_sq / near_lin，from w0）

| seed | e2 | near_sq | Delta near_sq | near_lin | Delta near_lin |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.570041 | 0.570547 | +0.000506 | 0.570146 | +0.000105 |
| 1 | 0.569880 | 0.570425 | +0.000545 | 0.570269 | +0.000389 |
| 2 | 0.570310 | 0.570417 | +0.000107 | 0.570063 | -0.000247 |
| mean | 0.570077 | 0.570463 | +0.000386 | 0.570159 | +0.000082 |

- near_sq：3/3 seeds 更差，平均 +0.000386；不是噪声方向。
- near_lin：2/3 更差、1/3 更好，平均 +0.000082；在 E2 的 seed 波动（sd 约 0.00022）以内，中性。
- asym_a3 / anneal 只有 seed 0；asym 的 +0.0012 远大于 seed 波动，anneal 的 -0.00004 在噪声内。

## 3. Active-set audit

### 3.1 dead / borderline dead / active mass（test, delta=0.035）

| 臂 | dead rate | borderline dead | active mass | n_active median |
|---|---:|---:|---:|---:|
| e0 | 0.7736 | 0.0384 | 0.0914 | 21 |
| e2 | 0.6038 | 0.0799 | 0.1253 | 28 |
| near_sq | 0.5862 | 0.0829 | 0.1275 | 28 |
| near_lin | 0.4951 | 0.1017 | 0.1418 | 32 |
| near_sq_rand | 0.6075 | 0.0797 | 0.1240 | 28 |
| near_sq_shuf | 0.6113 | 0.0789 | 0.1242 | 28 |
| asym_a3 | 0.5900 | 0.0788 | 0.1228 | 27 |
| asym_a3_near | 0.5516 | 0.0884 | 0.1305 | 28 |
| anneal | 0.5874 | 0.0828 | 0.1275 | 28 |
| anneal_near | 0.5661 | 0.0882 | 0.1328 | 29 |
| anneal_exp | 0.5960 | 0.0816 | 0.1272 | 28 |

主臂 3 seeds：

| 臂 | dead (s0/s1/s2) | borderline (s0/s1/s2) |
|---|---|---|
| e2 | 0.6038 / 0.5869 / 0.5815 | 0.0799 / 0.0816 / 0.0850 |
| near_sq | 0.5862 / 0.5813 / 0.5607 | 0.0829 / 0.0837 / 0.0882 |
| near_lin | 0.4951 / 0.5141 / 0.5020 | 0.1017 / 0.0994 / 0.1014 |

### 3.2 seed 稳定性（same-arm 跨 seed 的 active-set Jaccard，median）

| 臂 | Jaccard (s0-s1 / s0-s2 / s1-s2) | mean |
|---|---|---:|
| e2 | 0.741 / 0.708 / 0.842 | 0.764 |
| near_sq | 0.880 / 0.755 / 0.816 | 0.817 |
| near_lin | 0.800 / 0.904 / 0.833 | 0.846 |

near_lin / near_sq 的 active set 跨 seed 更稳定；但这没有转化为 chart NLL 收益。

### 3.3 delta 稳定性（同一 pack 内不同 delta 的 Jaccard，median）

| 臂 | 0.02 vs 0.035 | 0.035 vs 0.05 | 0.035 vs 0.1 |
|---|---:|---:|---:|
| e2_s0 | 0.656 | 0.773 | 0.472 |
| near_sq_s0 | 0.667 | 0.771 | 0.470 |
| near_lin_s0 | 0.667 | 0.781 | 0.485 |

三个臂的 delta 敏感性几乎一样；near 项没有改变 active set 对 delta 的敏感性。

## 4. 解释

1. near_sq 不成立。3/3 seeds 更差，平均 +0.00039；dead rate 只降 0.01-0.02，borderline dead 略升。它把少数段拉向阈值，但没有让 chart score 更好。
2. near_lin 是“阈值搬运”，不是“局部 d 更准”。dead rate 从约 0.59 降到约 0.50，但 borderline dead 从约 0.08 升到约 0.10，active mass 从约 0.127 升到约 0.14；chart NLL 中性（+0.00008）。它确实让更多段进入 active set，但没有改善图级排序。
3. asym a=3 不成立。+0.00119，远大于 seed 波动；dead rate 降了约 0.014，但代价是 chart NLL 显著变差。当前“特征混合 + 1/a 阻尼”的实现方向不对；若还要试，应只对“修改的梯度”做 1/a，而不是改 active features。
4. 退火没有明确收益。线性退火中性（-0.00004）；anneal_near 的 -0.0002 小于 placebo 的 -0.0003；指数退火 +0.00015。6 个外轮内，delta 从 0.10 退到 0.035 没有带来可复现的 chart NLL 增益。
5. placebo 反而略好。从 E2 热启动的 random/shuffled 候选集有 -0.0001 到 -0.0003 的小幅提升；这更像“从 E2 继续微调”的通用正则效应，而不是 near-threshold 机制。要完全排除，需要 from-w0 的 placebo；但主 near/asym 臂都是 from w0，且 near_sq/asym 已差于 E2，这个 caveat 不影响“机制没有收益”的结论。
6. dead-segment 不是当前 chart NLL 的主要瓶颈。三个机制都能改 dead rate，甚至提高 seed 稳定性，但没有转化为 chart NLL。继续调候选集/delta 的边际收益很低。

## 5. 决策建议

- 停止 near_sq、asym a=3、anneal_exp 作为 chart NLL 方向。
- near_lin 可以保留为鲁棒性/局部诊断的正则（dead rate 更低、seed 更稳），但不要声称它提升 chart NLL；若目标是部署排序，收益不足。
- 线性退火没有证据；不建议在 6 外轮预算内继续扫。若一定要试，只能增加外轮/更慢的 schedule，但那会改变与 E2 的预算对比。
- 下一步更值得做的是连续 ACC + 玩家能力的图级似然（mirt_exp / logsumexp），而不是继续调 delta 或 active set；或者先确认局部 d 的语义收益是否值得为 chart NLL 付出代价。
- 如果还需要一个干净的 placebo，应跑 from-w0 的 near_sq_rand；当前 placebo 是 from-E2，只能作为“E2 继续微调”的参照。

## 6. 产物与复现

HPC 结果根目录：

results/d2v_e1_e3/h4c/a20d/near_threshold/
  s0_full/ s1_full/ s2_full/          # e0/e2/near_sq/near_lin, 3 seeds
  asym_a3_full/                        # asym_a3, asym_a3_near
  anneal_full/                         # anneal, anneal_near, anneal_exp
  placebo_full/                        # near_sq_rand, near_sq_shuf (from E2)
  combined/paired_threshold.json       # 全部臂 vs E2 的 paired bootstrap
  audit_seed_stability.json            # 跨 seed active-set Jaccard / dead rate

关键命令：

python scripts/probe_near_threshold.py \
  --core-cache data/processed/h4c_a20d_core_states \
  --split-table data/processed/step1_h4c_s1.parquet \
  --arms e0,e2,near_sq,near_lin \
  --fit-pairs 2000000 --max-outer 6 --polish-steps 20 \
  --seed 0 --init w0 --save-audit \
  --near-margin 0.1 --near-lambda 0.01 \
  --out-dir results/d2v_e1_e3/h4c/a20d/near_threshold/s0_full

python scripts/audit_active_set.py \
  --packs e2_s0=.../s0_full/audit_e2_test.npz,... \
  --init w0=.../s0_full/audit_init_test.npz \
  --delta 0.035 --deltas 0.02,0.035,0.05,0.1 \
  --out .../audit_seed_stability.json

注：combined/paired_threshold.json 是在 HPC 上用 bootstrap_paired.py 生成的；本地 paired_local.json 是同一 pair 集的独立复算，点估计一致。
