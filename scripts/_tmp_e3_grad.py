
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from e3_common import BlockStore
from fit_order_heads import make_pair, pc_forward, pc_feat, pc_perms
import argparse

st = BlockStore("/tmp/blk_smoke.npz", order=True, device="cpu")
args = argparse.Namespace(d_model=32, heads=4, d_ff=64, layers=2, dropout=0.1, hidden=16)
inv, order = make_pair(args, "cpu", 0)
# gradient through index_copy scatter (as in train_head)
uniq = np.array([0, 1])
pos, chunks = [], []
for sel, vec, feat, time, mask in st.gather(uniq):
    chunks.append(inv(vec, feat, time, mask)); pos.append(np.asarray(sel))
r = torch.cat(chunks)
out = torch.zeros(2); out = out.index_copy(0, torch.as_tensor(np.concatenate(pos)), r)
loss = out.sum(); loss.backward()
print("grad ok", float(inv.inp.weight.grad.abs().sum()))
# positive control forward/backward
data = {"vec": torch.randn(4, 8, 512, dtype=torch.float16), "mass": torch.rand(4, 8),
        "ntok": torch.full((4, 8), 1500.0), "time": torch.arange(8).repeat(4,1).float()*30,
        "dur": torch.full((4,), 240.0), "mask": torch.ones(4,8,dtype=torch.bool), "n": 4}
permA = pc_perms(4, 8, np.random.default_rng(0), "cpu")
permB = pc_perms(4, 8, np.random.default_rng(1), "cpu")
ra = pc_forward(inv, data, torch.arange(4), permA)
rb = pc_forward(inv, data, torch.arange(4), permB)
l = F.binary_cross_entropy_with_logits(ra-rb, torch.tensor([1.,0.,0.5,1.]))
l.backward()
print("pc grad ok", float(l), "inv perm equal:", float((ra-rb).abs().max()))
# E4 head
sys.path.insert(0, "scripts")
from fit_global_aggregation import AggArm
for kind in ("mean","meang","softmax","transformer"):
    arm = AggArm(kind, dim=512, hidden=128, heads=4, ff=1024)
    z = torch.randn(5,512); g = torch.randn(5,32,512) if kind not in ("mean","meang") else torch.randn(5,512)
    y = arm(z,g).sum(); y.backward()
    print(kind, "ok", float(y))
