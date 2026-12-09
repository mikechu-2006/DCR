import sys, argparse, torch, numpy as np
sys.path.insert(0, "scripts")
import finetune_l512_bt as M
ap = argparse.ArgumentParser(); M.add_common(ap)
args = ap.parse_args([])
tr = M.Trainer(args)
ia, ib, y, w, uniq = tr.step_data(2)
charts = tr.loader.load(tr.bids_of(uniq))
micros = M.pack(charts, args.mb_tokens)
batches = M.build_batches(charts, micros, tr.device, tr.nch)
b = batches[1]
print("rows", b[0].shape[0], "Lmax", b[1].shape[1], "tok", int(b[2].sum()), flush=True)
for tag, grad in (("no_grad", False), ("grad", True)):
    torch.cuda.reset_peak_memory_stats()
    z = tr.graph_f.forward_z(b, grad=grad)
    print(tag, "peak=%.2fG alloc=%.2fG" % (torch.cuda.max_memory_allocated()/2**30,
                                           torch.cuda.memory_allocated()/2**30), flush=True)
    del z
