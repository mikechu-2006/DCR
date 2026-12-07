#!/bin/bash
# Collect GPU-hour usage from sacct for the E1/E3 implementation plan.
# Writes results/d2v_e1_e3/gpu_budget.json + gpu_budget.md.
# The job list is maintained in results/d2v_e1_e3/gpu_jobs.tsv (job<TAB>label<TAB>phase).
set -euo pipefail
ROOT="/home/mikechu/Documents/Projects/DCR"
HOST="${HPC_USER:-aiaa3111_l01_066}@hpc2login.hpc.hkust-gz.edu.cn"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=25"
cd "$ROOT"
mkdir -p results/d2v_e1_e3
LIST=results/d2v_e1_e3/gpu_jobs.tsv
if [ ! -f "$LIST" ]; then
  cat > "$LIST" <<'EOF'
14132121	h4c_pretrain_base8_a19d_a20d	H4c pretrain
14132122	h4c_canary	canary
14132127	h4c_behaviour_A	H4c s1 behaviour
14132124	a20shuf_train	track B attr
14132125	a20shuf_extract	track B attr
14136974	h4c_linear_a20d	linear
14136998	h4c_behaviour_C	H4c s1 behaviour
14136999	h4c_behaviour_D	H4c s1 behaviour
EOF
fi
mapfile -t JOBS < <(cut -f1 "$LIST" | sort -u)
IDS=$(IFS=,; echo "${JOBS[*]}")
$SSH "$HOST" "export PATH=/opt/slurm/bin:\$PATH; sacct -a -n -P -j $IDS --format=JobID%20,JobName%24,State%20,Elapsed%12" > results/d2v_e1_e3/sacct_budget.txt || true
python3 - "$LIST" results/d2v_e1_e3/sacct_budget.txt results/d2v_e1_e3/gpu_budget.json results/d2v_e1_e3/gpu_budget.md <<'PY'
import json, sys
from pathlib import Path
list_path, sacct_path, json_path, md_path = sys.argv[1:5]
jobs = []
for line in Path(list_path).read_text().splitlines():
    if line.strip():
        jid, label, phase = line.split("\t")
        jobs.append({"job": jid, "label": label, "phase": phase})
# only top-level job ids (skip .batch/.extern children) and only "real" runs
elapsed = {}
for line in Path(sacct_path).read_text().splitlines():
    parts = line.split("|")
    if len(parts) < 4:
        continue
    jid, _name, state, el = parts[0], parts[1], parts[2], parts[3]
    if "." in jid:
        continue
    try:
        h, m, s = [int(x) for x in el.split(":")]
        elapsed[jid] = (h * 3600 + m * 60 + s) / 3600.0
    except Exception:
        elapsed[jid] = 0.0
# array jobs: sum child tasks when the parent has no elapsed
parent = {}
for line in Path(sacct_path).read_text().splitlines():
    parts = line.split("|")
    if len(parts) < 4:
        continue
    jid, _name, _state, el = parts[0], parts[1], parts[2], parts[3]
    if "." in jid:
        continue
    if "_" in jid:
        base = jid.split("_")[0]
        try:
            h, m, s = [int(x) for x in el.split(":")]
            parent[base] = parent.get(base, 0.0) + (h * 3600 + m * 60 + s) / 3600.0
        except Exception:
            pass
rows = []
for j in jobs:
    jid = j["job"]
    hours = elapsed.get(jid, 0.0) or parent.get(jid, 0.0)
    rows.append({**j, "elapsed_h": round(hours, 3), "gpu_h": round(hours, 3)})
phase = {}
for r in rows:
    phase.setdefault(r["phase"], 0.0)
    phase[r["phase"]] += r["gpu_h"]
total = round(sum(r["gpu_h"] for r in rows), 3)
out = {"jobs": rows, "phase_gpu_h": {k: round(v, 3) for k, v in phase.items()},
       "total_gpu_h": total, "note": "1 job = 1 GPU; elapsed wall time from sacct"}
Path(json_path).write_text(json.dumps(out, indent=1) + "\n")
lines = ["# GPU-hour budget (E1/E3 implementation plan)", "",
         "1 GPU per job; hours = sacct Elapsed.", "",
         "| job | label | phase | elapsed h |", "|---|---|---|---:|"]
for r in rows:
    lines.append(f"| {r['job']} | {r['label']} | {r['phase']} | {r['elapsed_h']:.3f} |")
lines += ["", "| phase | GPU-h |", "|---|---:|"]
for k, v in sorted(phase.items()):
    lines.append(f"| {k} | {v:.3f} |")
lines.append(f"| **total** | **{total:.3f}** |")
lines += ["", "Pending/cancelled jobs contribute 0 until they run.",
          "Re-run scripts/hpc_gpu_budget.sh after new jobs finish."]
Path(md_path).write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
