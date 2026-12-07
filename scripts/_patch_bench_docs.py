from pathlib import Path

# 1) append benchmark section to docs/d2v_attr_results.md
p = Path('docs/d2v_attr_results.md')
t = p.read_text()
anchor = "## 8. 产物索引"
assert anchor in t
sec = """## 9. VSRG Dan Benchmark 对照（isotonic 5 折，2026-11-26 补跑）

把 a0d / a17d / a20d 三臂放到官方 VSRG Dan Benchmark（1,382 行，社区 Dan 标签）上：
在 randommerge 上拟合 <code>linear_extra</code>，再做 **5 折 chart-group LOCV isotonic**
校准（seed 0，bootstrap 1000）。完整协议、配对 Δ 与 family/pattern/难度带分桶见
[benchmark_attr_ablation.md](benchmark_attr_ablation.md)。

| 方法 | MAE | 95% bootstrap CI |
|---|---:|---:|
| A0D（8ch） | 0.4947 | [0.4654, 0.5273] |
| A17D（17ch = a20d − SV/kiai） | 0.4472 | [0.4206, 0.4748] |
| A20D（20ch = +SV/kiai） | **0.4396** | [0.4130, 0.4677] |
| D2V_L（旧 8ch D2V） | 0.4527 | [0.4270, 0.4821] |
| RM_L（CM3P legacy + linear_extra） | 0.4216 | [0.3965, 0.4481] |
| Sunny isotonic（published） | 0.3367 | [0.3155, 0.3587] |

配对 ΔMAE（chart_group bootstrap 1000；负 = 前者更好）：
A17D−A0D **-0.0475 [-0.0650, -0.0316]**；A20D−A17D -0.0076 [-0.0249, +0.0086]；
A20D−A0D **-0.0551 [-0.0746, -0.0366]**；A20D−D2V_L -0.0131 [-0.0308, +0.0040]；
A20D−RM_L +0.0180 [-0.0054, +0.0422]。排除与 randommerge 训练图重叠的 217 行后结论不变。

**读法**：属性通道在 Dan benchmark 上有效（8ch→20ch 显著更好），但增益主要来自
tempo/beat/bar（A17D 已显著优于 A0D），SV/kiai 的边际不显著。这与 DCR rank-NLL 上
“SV/kiai 承担几乎全部增益”的结论相反——Dan 标签是社区难度分级、DCR 是玩家 ACC 序，
两者不可互比；且 benchmark 只有 1,382 行、单 seed，0.008 的 Δ 低于该口径可检测量级。
A20D 点估计优于旧 D2V_L，但仍不及 RM_L 与 Sunny。

"""
t = t.replace(anchor, sec + anchor, 1)
p.write_text(t)
print('d2v_attr_results updated')

# 2) results/README rows
rp = Path('results/README.md')
rt = rp.read_text()
anchor2 = None
for line in rt.splitlines():
    if line.startswith('| [benchmark/]'):
        anchor2 = line
        break
assert anchor2 is not None
row = ("| [benchmark_attr/](benchmark_attr/) | a0d/a17d/a20d 三臂的 VSRG Dan Benchmark 消融：三臂内容表、"
       "randommerge linear_extra 模型、benchmark 预测、isotonic 5 折 OOF 校准与分桶 | "
       "[scripts/slurm/bench_attr_extract.sbatch](../scripts/slurm/bench_attr_extract.sbatch)、"
       "[scripts/local_bench_attr.sh](../scripts/local_bench_attr.sh) | "
       "[docs/benchmark_attr_ablation.md](../docs/benchmark_attr_ablation.md) |\n")
rt = rt.replace(anchor2, row + anchor2, 1)
anchor3 = None
for line in rt.splitlines():
    if line.startswith('| 属性通道 1-seed pilot'):
        anchor3 = line
        break
assert anchor3 is not None
row3 = ("| VSRG Dan Benchmark 消融（isotonic 5 折）：A20D MAE 0.4396 vs A0D 0.4947；"
        "增益主要来自 tempo/beat/bar（A17D 0.4472，SV/kiai 边际不显著） | "
        "[benchmark_attr/eval/summary.csv](benchmark_attr/eval/summary.csv)、"
        "[benchmark_attr/eval/oof.parquet](benchmark_attr/eval/oof.parquet) | "
        "[docs/benchmark_attr_ablation.md](../docs/benchmark_attr_ablation.md) |\n")
rt = rt.replace(anchor3, row3 + anchor3, 1)
rp.write_text(rt)
print('results README updated')

# 3) plan 0.6 bullet
pp = Path('docs/plans/2026-11-24_d2v_structured_inputs_plan.md')
pt = pp.read_text()
anchor4 = "* **仍缺**：5 split seeds 的 CI"
assert anchor4 in pt
add = """* **VSRG Dan Benchmark（isotonic 5 折，2026-11-26 补跑）**：a0d 0.4947 → a17d 0.4472 →
  a20d 0.4396 MAE；A17D−A0D 配对 −0.0475（CI 排除 0），A20D−A17D −0.0076（CI 跨 0）。
  → benchmark 上增益主要来自 tempo/beat/bar，与 DCR rank-NLL 上 SV/kiai 主导的结论相反；
  两个标签轴不可互比，单 seed、1,382 行，不能据此否定 SV/kiai。详见
  [benchmark_attr_ablation.md](../../docs/benchmark_attr_ablation.md)。
"""
pt = pt.replace(anchor4, add + anchor4, 1)
pp.write_text(pt)
print('plan updated')
