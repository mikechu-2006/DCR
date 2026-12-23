"""Frozen H60 forward. Run at repo root with python -Bu - SEED < this_file > seed.npz."""
import io
import math
import sys

import numpy as np
import torch
from torch.nn import functional as F
from scripts import cnn_sv35_nocap_train as exp
from dcr.cnn_history import square_threshold

SIGMA_MS = (0, 10, 20, 40, 80, 160, 320, 640, 1280)
SCALES = (.4, .6)


def blur(p, valid, sigma_ms):
    """Redistribute each onset within the chart, with unit mass even at boundaries."""
    if sigma_ms == 0:
        return p
    radius = math.ceil(4 * sigma_ms / 20)
    t = torch.arange(-radius, radius + 1, device=p.device, dtype=p.dtype)
    kernel = torch.exp(-.5 * (t * (20 / sigma_ms)).square())[None, None]

    def conv(a):
        return F.conv1d(a[:, None], kernel, padding=radius)[:, 0]

    denom = conv(valid.to(p.dtype)).clamp_min(1)
    return conv(p / denom) * valid


def pool(r, p, lengths, shift):
    valid = torch.arange(p.size(1), device=p.device)[None] * 2 < lengths[:, None]
    torch._assert_async(((p == 0) | valid).all())
    mass = p.sum(1)
    output = []
    for sigma in SIGMA_MS:
        q = blur(p, valid, sigma)
        torch._assert_async(((q.sum(1)-mass).abs() < 1e-5 * mass).all())
        d, w = square_threshold(r, q, delta=SCALES[0]**2)
        d6 = square_threshold(r, q, delta=SCALES[1]**2)[0]
        output.append(torch.stack((d + shift, d6 + shift, (q * (p == 0)).sum(1)/mass,
                                   (w * (p == 0)).sum(1), 1/w.square().sum(1)), dim=1))
    return torch.stack(output, dim=1)


@torch.inference_mode()
def export(seed, local=False):
    torch.cuda.set_per_process_memory_fraction(min(1., 7*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cudnn.allow_tf32 = False
    stats = exp.job.read(exp.base.moments.STATS)
    charts = exp.p4.chart_table().sort_index()
    od = (charts.od - stats['scaler']['mean']) / stats['scaler']['std']
    cache = exp.job.rf.old.Inputs(exp.Notes(), od.astype(np.float32).to_dict())
    data = dict(seed=seed, sigma=SIGMA_MS, scales=SCALES)
    for arm, subdir in [('B','old90/Old90'), ('C','noise90/C')]:
        path = exp.p4.RUN_DIR / subdir / str(seed) / 'final.pt'
        ck = torch.load(path, map_location='cpu', weights_only=True)
        cfg = ck['config']
        assert cfg['seed'] == seed and cfg['budget_arm'] == {'B':'Old90','C':'C90'}[arm]
        assert cfg['stats'] == exp.train.digest(exp.base.moments.STATS)
        data[arm+'_sha'] = exp.train.digest(path)
        net = exp.base.NoSV('H60', seed, stats)
        exp.attach(net, arm)
        exp.attach(net, 'U')
        net.load_state_dict(ck['model'])
        net.cuda().eval()
        for part in ('val','test'):
            ids = charts.index[charts.split == part].tolist()
            rows = {}
            for group in exp.train.groups(ids, cache.frames, exp.job.rf.MAX_FRAMES):
                x,z,p,n = cache.batch(group)
                p,n = p.cuda(), n.cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    d, aux = net(x.cuda(), z, p, n, return_details=True)
                if local:
                    scores = aux['r'].float().cpu().numpy()
                    shifts = aux['shift'].float().cpu().numpy()
                    for j, chart in enumerate(group):
                        rows[chart] = (scores[j, :(cache.frames[chart]+1)//2].copy(), shifts[j])
                    continue
                result = pool(aux['r'], p, n, aux['shift'])
                torch.testing.assert_close(result[:,0,0], d, atol=1e-6, rtol=0)
                rows.update(zip(group, result.cpu().numpy(), strict=True))
            data[part+'_ids'] = np.asarray(ids)
            if local:
                data[arm+'_'+part] = np.concatenate([rows[i][0] for i in ids])
                data[arm+'_'+part+'_shift'] = np.array([rows[i][1] for i in ids]).reshape(-1)
            else:
                data[arm+'_'+part] = np.array([rows[i] for i in ids])
            print(seed,arm,part,len(ids),torch.cuda.max_memory_allocated(),file=sys.stderr,flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == '__main__':
    export(int(sys.argv[1]), '--local' in sys.argv)
