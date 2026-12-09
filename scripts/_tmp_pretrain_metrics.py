import json, glob, numpy as np, os
runs = []
for r in ("l128","l512"):
    for s in (0,1,2):
        p=f"archive/transfer/pretrain_metrics/{r}/s{s}/metrics.jsonl"
        recs=[json.loads(l) for l in open(p) if l.strip()]
        train=[x for x in recs if "loss" in x]
        val=[x for x in recs if "val_loss" in x]
        # epoch-end train loss: last train record per epoch
        ep_train={}
        for x in train:
            ep_train[x["epoch"]]=x
        ep_val={x["epoch"]: x["val_loss"] for x in val}
        last=max(ep_train)
        rows=[]
        for e in sorted(ep_train):
            rows.append((e+1, ep_train[e].get("step"), round(ep_train[e]["loss"],6),
                         round(ep_val.get(e, float("nan")),6)))
        runs.append(dict(run=f"{r}/s{s}", epochs=last+1, last_step=ep_train[last].get("step"),
                         last_lr=ep_train[last].get("lr"), rows=rows,
                         val=[ep_val.get(e) for e in sorted(ep_train)]))
for x in runs:
    print("==", x["run"], "epochs", x["epochs"], "last_step", x["last_step"], "lr", x["last_lr"])
    print("   ep  step   train      val")
    for row in x["rows"]:
        print("   %2d %6s %8.6f %8.6f" % row)
    v=[q for q in x["val"] if q is not None]
    d=np.diff(v)
    print("   val: first %.6f last %.6f min %.6f@ep%d | last3 deltas %s" % (
        v[0], v[-1], min(v), int(np.argmin(v))+1, [round(float(z),6) for z in d[-3:]]))
json.dump(runs, open("archive/transfer/pretrain_metrics/summary.json","w"), indent=1)
