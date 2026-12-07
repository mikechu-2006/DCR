
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import fit_pool_mlp_swap as M

d = "/tmp/fake_tok"
import os, shutil
shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
# 2 charts: chart 100 has 5 tokens, 101 has 3
charts = pd.DataFrame({"beatmap_id":[100,101], "row_start":[0,5], "n_rows":[5,3],
                       "mass":[5.0,3.0], "n_segments":[1,1], "split":["train","train"]})
charts.to_parquet(d+"/charts.parquet")
rows = np.concatenate([np.full(5,100), np.full(3,101)])
idx = pd.DataFrame({"beatmap_id": rows.astype(np.int64), "segment_idx": np.zeros(8, np.int16),
                    "token_idx": np.arange(8), "p_i": np.ones(8, np.float32),
                    "row": np.arange(8, dtype=np.int64)})
idx.to_parquet(d+"/index.parquet")
h = np.random.default_rng(0).normal(size=(8,512)).astype(np.float16)
h.tofile(d+"/h.bin")
canonical = {"train": np.array([100,101]), "val": np.array([100,101]), "test": np.array([100,101])}
cache = M.TokenCache(d, canonical, torch.device("cpu"))
print("p", cache.p.shape, "slices", {k: v["n_rows"] for k,v in cache.slices.items()})
model = M.MLP(512, 16)
r = M.token_residual(model, cache, "train", np.array([0,1]))
print("res", r.shape, r.detach().numpy())
r.sum().backward()
print("grad ok", float(model.l1.weight.grad.abs().sum()))
# mass-mean formula check: pooled = sum p*g / sum p with p=1 -> mean
with torch.no_grad():
    z = torch.zeros(2)
print("done")
