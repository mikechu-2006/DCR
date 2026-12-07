
import pandas as pd, numpy as np
man = pd.read_parquet("data/processed/full_chart_segments.parquet")
man = man.sort_values(["beatmap_id","segment_idx"])
man["nfull"] = man.n_tokens // 1500
man["ntail"] = (man.n_tokens % 1500 > 0).astype(int)
man["nblocks"] = man.nfull + man.ntail
per = man.groupby("beatmap_id").agg(blocks=("nblocks","sum"), full=("nfull","sum"),
    ntok=("n_tokens","sum"), split=("split","first"), nseg=("segment_idx","nunique"))
print("segments", len(man), "charts", len(per))
print("total blocks", int(per.blocks.sum()), "full blocks", int(per.full.sum()))
print("charts per split:", per.groupby("split").size().to_dict())
print("blocks per split:", per.groupby("split").blocks.sum().to_dict())
print("Kmax", int(per.blocks.max()))
print(per.blocks.describe().round(2).to_dict())
for s in ("train","val","test"):
    sub = per[per.split==s]
    print(s, "charts", len(sub), "full>=4:", int((sub.full>=4).sum()), "full>=2:", int((sub.full>=2).sum()))
dur = per.ntok/50.0
print("dur sec quantiles", np.percentile(dur,[0,25,50,75,95,99,100]).round(1))
print("charts 300-500s", int(((dur>=300)&(dur<=500)).sum()), "le120", int((dur<=120).sum()), "le500", int((dur<=500).sum()))
print("multi-seg charts", int((per.nseg>1).sum()))
