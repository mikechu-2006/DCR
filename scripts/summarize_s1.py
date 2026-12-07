#!/usr/bin/env python
"""Build results/d2v_e1_e3/s1_summary.{json,md} from eval/paired JSONs."""
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/d2v_e1_e3/h4c/a20d"
OUT = ROOT / "results/d2v_e1_e3"

evals = {}
for budget in ("1m", "300k"):
    for path in sorted(glob.glob(str(BASE / budget / "s1" / "eval_*.json"))):
        arm = path.split("eval_")[-1].replace(".json", "")
        d = json.load(open(path))["signals"]["d"]
        evals.setdefault(budget, {})[arm] = {
            k: d[k] for k in ("nll_per_instance", "captured_strict", "n_strict",
                              "ceiling_nll", "n_maps")}

pairs = {}
for path in sorted(glob.glob(str(BASE / "*" / "s1" / "paired_*.json"))):
    budget = path.split("/")[-3]
    name = path.split("paired_")[-1].replace(".json", "")
    d = json.load(open(path))
    pairs.setdefault(budget, {})[name] = {
        k: d[k] for k in ("delta", "ci_player", "ci_chart", "nll_a", "nll_b",
                          "n_pairs_strict")}

out = {"protocol": "H4c s1 (mapset-clean, ATTR=a20d, model seed 0)",
       "evals": evals, "paired": pairs,
       "note": "same runner/flags as docs/d2v_e1_e3_implementation.md §6; "
               "ceiling cache built on HPC, eval run locally with warm cache"}
(OUT / "s1_summary.json").write_text(json.dumps(out, indent=1) + "\n")

lines = ["# E1/E3 implementation — s1 results (ATTR=a20d)", "",
         "Protocol: H4c s1, 1M pair views, 300k atomic snapshot, model seed 0; "
         "ceiling 0.513483; n_strict 3,517,702.", "",
         "| arm | 1M NLL | 1M captured | 300k NLL | 300k captured |",
         "|---|---:|---:|---:|---:|"]
for arm in ("A", "C", "D", "Linear"):
    e1 = evals.get("1m", {}).get(arm)
    e3 = evals.get("300k", {}).get(arm)
    lines.append("| %s | %s | %s | %s | %s |" % (
        arm,
        "%.5f" % e1["nll_per_instance"] if e1 else "—",
        "%.4f" % e1["captured_strict"] if e1 else "—",
        "%.5f" % e3["nll_per_instance"] if e3 else "—",
        "%.4f" % e3["captured_strict"] if e3 else "—"))
lines += ["", "## paired deltas (a − b; negative = a better)", "",
          "| budget | comparison | delta | player CI | chart CI |",
          "|---|---|---:|---|---|"]
for budget in ("1m", "300k"):
    for name, d in pairs.get(budget, {}).items():
        a, b = name.split("_vs_")
        lines.append("| %s | %s vs %s | %+.5f | [%+.5f, %+.5f] | [%+.5f, %+.5f] |"
                     % (budget, a, b, d["delta"], d["ci_player"][0],
                        d["ci_player"][1], d["ci_chart"][0], d["ci_chart"][1]))
lines += ["", "## GPU hours", "",
          "C 1M run 2.467 GPU-h, D 1M run 2.225 GPU-h (incl. both score passes); "
          "A 2.160; pretrain 1.609; Linear 0.644; canary 0.319; track-B 0.792; "
          "total 10.216 GPU-h (see gpu_budget.md).", "",
          "## Notes", "",
          "- D−C at 1M = −0.00214 (player CI excludes 0, chart CI crosses 0); "
          "at 300k ≈ +0.0002. Teacher gain is much smaller than E3 on 8ch "
          "(−0.0132) and below the pre-registered −0.005 gate: directionally "
          "positive but small.",
          "- C−A = −0.01445 (1M) / −0.02088 (300k): attr backbone + finetune "
          "clearly beats 8ch finetune.",
          "- C−Linear = −0.00848 (1M): finetune beats frozen content probe; "
          "chart CI barely excludes 0.",
          "- Linear uses full-window extract.py aggregation + train-only linear "
          "probe; C/D use 4 random windows + MLP head. Not identical aggregation."]
(OUT / "s1_summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
