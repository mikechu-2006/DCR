
import sys, numpy as np, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from dcr.threshold_pool import threshold_pool

torch.manual_seed(0)
rng = np.random.default_rng(0)
C, K = 3, 7
d = torch.tensor(rng.normal(size=(C, K)), dtype=torch.float32, requires_grad=True)
p = torch.tensor(np.abs(rng.normal(size=(C, K))), dtype=torch.float32)
valid = torch.tensor(rng.random((C, K)) > 0.2)
p = p * valid.float()
delta = 0.2
x, active, diag = threshold_pool(d, p, valid, delta=delta)
print("x", x.detach().numpy())
# brute force: sum p (d-x)_+ = delta * P
for c in range(C):
    pv = p[c][valid[c]].numpy().astype(np.float64)
    dv = d[c][valid[c]].detach().numpy().astype(np.float64)
    P = pv.sum()
    def f(xx):
        return float((pv * np.maximum(dv - xx, 0)).sum() - delta * P)
    lo, hi = dv.min() - 10.0, dv.max() + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    print("chart", c, "pool", float(x[c]), "brute", 0.5*(lo+hi), "P", P, "active", int(active[c].sum()))
x.sum().backward()
print("grad ok", float(d.grad.abs().sum()) > 0, float(d.grad.abs().sum()))
# endpoint check: delta huge -> x = mean - delta, ranking identical to mean
d2 = d.detach().clone()
for dlt in (10.0,):
    x2, _, _ = threshold_pool(d2, p, valid, delta=dlt)
    for c in range(C):
        pv = p[c][valid[c]].numpy().astype(np.float64)
        dv = d2[c][valid[c]].numpy().astype(np.float64)
        print("endpoint chart", c, float(x2[c]), "mean-delta", float((pv*dv).sum()/pv.sum() - dlt))
