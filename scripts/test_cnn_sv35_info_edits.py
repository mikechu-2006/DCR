"""Protocol checks for synthetic E2 probes. No chart files or checkpoints."""
import numpy as np
import pandas as pd
import torch

from scripts import cnn_sv35_info_edits as e


def examples():
    times = np.arange(-1900,1901,100)
    center = np.column_stack([times,np.arange(len(times))%4,np.full(len(times),-1)]).astype(np.int32)
    full = center[np.abs(times)<940]
    return list(e.cases(1,center,full,full[::4]))


def test_gap_pairing():
    edits = examples()
    for phase in e.PHASES:
        for gap in e.GAPS:
            group = [x for x in edits if x[0]['gap_ms']==gap and x[0]['phase_ms']==phase]
            x,p,center = e.encode(group)
            assert len(group)==16 and torch.equal(p,p[0].expand_as(p))
            assert torch.all(p[:,center]==1) and torch.all(p[:,center-gap//20]==1)
            torch.testing.assert_close(x[:,:4].sum(1), x[0,:4].sum(0).expand_as(x[:,0]))
            for variant,k in [('same',1),('different',3)]:
                labels = [l for l,_,_ in group if l['variant']==variant]
                for key in ('first','last'):
                    np.testing.assert_array_equal(np.bincount([l[key] for l in labels]),[k]*4)


def test_slot_pairing_and_protected_center():
    edits = [item for item in examples() if item[1]==15000]
    for phase in e.PHASES:
        for mirror in (0,1):
            for exp in ('continuity','direction','direction_far'):
                a,b = [item for item in edits if item[0]['phase_ms']==phase and
                       item[0]['mirror']==mirror and item[0]['experiment']==exp]
                x,p,c = e.encode([a,b])
                np.testing.assert_array_equal(np.bincount(a[2][:,1]),np.bincount(b[2][:,1]))
                assert p[0].sum()==p[1].sum()
                radius = 800 if exp=='direction_far' else 200
                protected = x[:,:,2*c-radius:2*c+radius+1]
                assert torch.equal(*protected) and not torch.equal(*x)


def test_delta_uses_equal_variant_weight():
    rows = [dict(architecture='H60',seed=0,**label,notes=len(events),
                 r=float(label['variant'] in ('same','continuous','past','past_far')),d=1.)
            for label,_,events in examples()]
    paired = e.contrasts(pd.DataFrame(rows))
    assert len(paired)==len(e.PHASES)*(len(e.GAPS)+3)
    assert paired.r.eq(1).all() and paired.d.eq(0).all()
