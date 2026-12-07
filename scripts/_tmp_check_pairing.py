import json
from pathlib import Path
R = Path("results/s512l_attention_radius_20261205")
print("== batch hash pairing ==")
for s in (1, 2):
    hl = {}
    for r in ("l128", "l512"):
        p = R / "pretrain" / r / f"s{s}" / "batch_hash.json"
        d = json.loads(p.read_text())
        hl[r] = d["hashes"]
    same = hl["l128"] == hl["l512"]
    print(f"seed{s}: n={len(hl['l128'])} identical={same} first={hl['l128'][0][:12]} {hl['l512'][0][:12]}")
print("== extraction manifests ==")
for r in ("l128", "l512"):
    for s in (1, 2):
        for e in ("ep03", "ep05"):
            d = json.loads((R / "emb" / r / f"s{s}" / e / "manifest.json").read_text())
            print(r, f"s{s}", e, {k: d.get(k) for k in ("step", "window", "upper_window", "charts", "segments")})
print("== val curves (SSL, fixed mask) ==")
for r in ("l128", "l512"):
    for s in (1, 2):
        d = json.loads((R / "pretrain" / r / f"s{s}" / "summary.json").read_text())
        print(r, f"s{s}", "stop", d.get("stop_epoch"), "best", d.get("best_epoch"),
              "val", [round(float(x["val_loss"]), 6) for x in d.get("val_curve", [])])
print("== seed0 ep05 vs ep08 (old account reference) ==")
print("s0 l128 val_curve available in old results (checked earlier); ep05 B delta -0.00655, ep08 -0.00744")
