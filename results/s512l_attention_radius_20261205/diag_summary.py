import glob
import json
import os

O = "diag"
print("[remote] === matrix test records (ensemble test record NLL) ===")
for p in sorted(glob.glob(O + "/matrix_*/results.json")):
    d = json.load(open(p))
    print("##", p)
    for r in d:
        for ep in d[r]:
            print("  ", r, ep,
                  {a: round(d[r][ep][a]["ensemble"]["test"]["record"], 6)
                   for a in d[r][ep]})
print("[remote] === bootstrap deltas (test record; last arm minus ref) ===")
for p in sorted(glob.glob(O + "/*.json")):
    n = os.path.basename(p)[:-5]
    try:
        d = json.load(open(p))
        arms = [a for a in d.get("arms", {}) if a != d.get("ref")]
        ref = d.get("ref")
        r = d.get("arms", {})
        if ref in r and len(arms) == 1:
            arm = arms[0]
            print(n, ref, round(r[ref]["test"]["record_nll"], 6),
                  arm, round(r[arm]["test"]["record_nll"], 6),
                  "delta", round(r[arm]["delta_vs_ref"]["record"]["mean"], 6),
                  "ci", [round(x, 6) for x in r[arm]["delta_vs_ref"]["record"]["ci95"]])
    except Exception as exc:
        print(n, "ERR", exc)
print("SUMMARY_DONE")
