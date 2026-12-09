
import pandas as pd, numpy as np
df=pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet")
df["beatmap_id"]=df["beatmap_id"].astype(np.int64)
for sp in ("train","val","test"):
    sub=df[df.split==sp]
    print(sp, "rows", len(sub), "charts", sub.beatmap_id.nunique(),
          "players", sub.player_id.nunique(), "player_base", sub.player_id_base.nunique())
tr=df[df.split=="train"]; va=df[df.split=="val"]; te=df[df.split=="test"]
for sp,sub in (("val",va),("test",te)):
    print(sp, "player_base ∩ train:", len(set(sub.player_id_base)&set(tr.player_id_base)),
          "/", sub.player_id_base.nunique(),
          "| charts ∩ train:", len(set(sub.beatmap_id)&set(tr.beatmap_id)))
print("val charts ∩ test:", len(set(va.beatmap_id)&set(te.beatmap_id)))
print("val player_base ∩ test:", len(set(va.player_id_base)&set(te.player_id_base)))
# how many test clusters have >=2 charts
print("test rows/chart mean", len(te)/te.beatmap_id.nunique())
