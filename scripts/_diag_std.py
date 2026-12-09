import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "scripts")
from fit_core_readout import pair_arrays, fit_beta, metrics
from fit_radius_readout_matrix import ResidualArm

R = "/data/disk2/home/wchu663/DCR"
HD = R + "/results/e3_e4/headvar/tenseed_sched10_l512ep08/l512/ep08"
run = R + "/results/l512_b_finetune_20261208/s00"
segs = pd.read_parquet(R + "/data/processed/full_chart_segments.parquet")
ids = sorted(segs[segs.split == "val"].beatmap_id.unique())
df = pd.read_parquet(R + "/data/processed/step1_h4c_fixed180_a995_split.parquet")
pairs = pair_arrays(df[df.split == "val"], {b: i for i, b in enumerate(ids)}, 0, 0)
ia, ib, y, w, pp = pairs

st = np.load(HD + "/feature_stats.npz")
mu0, sd0 = st["mu"].astype(np.float32), st["sd"].astype(np.float32)
w_a = np.load(HD + "/A/w_A.npy").astype(np.float32)

def load_head(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    h = ResidualArm(512, 128, use_h=False, use_f=True)
    sd = ck.get("state_dict") if "state_dict" in ck else ck.get("head")
    h.load_state_dict(sd); h.eval()
    return h

h0 = load_head(HD + "/B/s00/head.pt")
ck = torch.load(run + "/step_000100/top4_ft/encoder.pt", map_location="cpu", weights_only=False)
h100 = ResidualArm(512, 128, use_h=False, use_f=True)
h100.load_state_dict(ck["head"]); h100.eval()

def score(u, mu, sd, head):
    zh = (u - mu) / sd
    zt = torch.from_numpy(np.ascontiguousarray(zh, dtype=np.float32))
    with torch.no_grad():
        s = zt @ torch.from_numpy(w_a) + head(zt, zt)
    return s.numpy().astype(np.float64)

def rec(x):
    b, _ = fit_beta(x, ia, ib, y, w)
    return metrics(x, ia, ib, y, w, pp, b)["record"]

zv = np.load(run + "/step_000100/top4_ft/zval.npz")
u = zv["u"]
zh = np.load(run + "/step_000100/head_only/zval.npz")["u"]
mu_v, sd_v = u.mean(0), np.where(u.std(0) > 1e-9, u.std(0), 1.0)
print("head_only (its own z, archived stats)  %.6f" % rec(score(zh, mu0, sd0, load_head(run + "/step_000100/head_only/head.pt"))))
print("step0 base                              %.6f" % rec(score(zh, mu0, sd0, h0)))
print("FT z + step0 head + archived stats      %.6f" % rec(score(u, mu0, sd0, h0)))
print("FT z + FT head   + archived stats       %.6f" % rec(score(u, mu0, sd0, h100)))
print("FT z + step0 head + VAL mu/sd           %.6f" % rec(score(u, mu_v, sd_v, h0)))
print("FT z + FT head   + VAL mu/sd            %.6f" % rec(score(u, mu_v, sd_v, h100)))
print("FT z + step0 head + arch mu, VAL sd     %.6f" % rec(score(u, mu0, sd_v, h0)))
print("FT z + step0 head + VAL mu, arch sd     %.6f" % rec(score(u, mu_v, sd0, h0)))
print("drift: rms(mu_v-mu0)/sd0 %.4f  median|log sd_v/sd0| %.4f"
      % (float(np.sqrt(np.mean(((mu_v - mu0) / sd0) ** 2))),
         float(np.median(np.abs(np.log(sd_v / sd0))))))
