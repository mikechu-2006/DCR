
import sys, numpy as np, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from e3_common import BlockStore, BlockHead, residual
from fit_order_heads import make_pair
import argparse

# synthetic 2-chart block cache
rng = np.random.default_rng(0)
rows = []
for ci, k in enumerate([6, 9]):
    for b in range(k):
        rows.append(dict(bid=100+ci, seg=0, block=b, sf=b*3000, ef=(b+1)*3000,
                         mass=float(rng.uniform(1,10)), ntok=1500))
ids = np.array([r["bid"] for r in rows], np.int64)
vec = rng.normal(size=(len(rows),512)).astype(np.float16)
mass = np.array([r["mass"] for r in rows], np.float32)
ntok = np.array([r["ntok"] for r in rows], np.float32)
first = np.zeros(len(rows), bool); first[[0,6]] = True
last = np.zeros(len(rows), bool); last[[5,14]] = True
np.savez_compressed("/tmp/blk_smoke.npz", ids=ids, vec=vec, mass=mass, ntok=ntok,
    seg=np.zeros(len(rows), np.int16), block_idx=np.array([r["block"] for r in rows], np.int16),
    start_frame=np.array([r["sf"] for r in rows], np.int32),
    end_frame=np.array([r["ef"] for r in rows], np.int32), first=first, last=last)
st = BlockStore("/tmp/blk_smoke.npz", order=True, device="cpu")
print("K", st.K, "feat_dim", st.feat_dim, "all_full", st.all_full)
chunks = st.gather(np.arange(st.n_charts))
for sel, v, f, t, m in chunks:
    print("chunk", sel, v.shape, f.shape, t.shape, m.sum(1))
args = argparse.Namespace(d_model=32, heads=4, d_ff=64, layers=2, dropout=0.1, hidden=16)
inv, order = make_pair(args, "cpu", 0)
print("clone equal:", torch.allclose(inv.inp.weight[:, :4], order.inp.weight[:, :4]),
      torch.allclose(order.inp.weight[:, 4:], torch.zeros_like(order.inp.weight[:, 4:])))
idx = np.arange(st.n_charts)
r_inv = residual(inv, st, idx)
r_ord = residual(order, st, idx)
print("init residual equal:", float((r_inv - r_ord).abs().max()))
# permutation invariance of inv head
for r in range(3):
    rp = residual(inv, st, idx, permute=True, rng=np.random.default_rng(r))
    rq = residual(order, st, idx, permute=True, rng=np.random.default_rng(r))
    print("rep", r, "inv max|d|", float((rp - r_inv).abs().max()),
          "order max|d|", float((rq - r_ord).abs().max()))
# gradient path check
loss = (residual.__globals__ if False else None)
from fit_order_heads import pc_feat
m = torch.zeros(2,6, dtype=torch.bool); m[:] = True
feat = pc_feat(torch.rand(2,6), torch.full((2,6),1500.0), torch.rand(2,6)*180, torch.full((2,),180.0))
print("pc_feat", feat.shape)
