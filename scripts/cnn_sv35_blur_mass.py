"""Build head and equal head/tail mass from verified chart files, without player records."""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_sv35_raster as raster

ROOT = p4.RUN_DIR/'blur'


def counts(events):
    starts, _, ends = events.T
    n = (raster._length(events)+1)//2
    ln = ends >= 0
    heads = raster._nearest(starts)//2
    tails = raster._nearest(ends[ln])//2
    head = np.bincount(heads, minlength=n)
    both = 2*head - np.bincount(heads[ln], minlength=n) + np.bincount(tails, minlength=n)
    assert both.sum() == 2*len(events) and both.min() >= 0 and both.max() <= 255
    return head, both.astype(np.uint8)


def main():
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    table = p4.chart_table().query('split != "train"').sort_index()
    hist = p4.history.ChartCache(p4.history.CACHE_DIR)
    rows, ratio = [], []
    for i, row in enumerate(table.itertuples()):
        ev = raster._events(p4.history.OSU_DIR/f'{row.Index}.osu',row.checksum,row.notes)
        head, both = counts(ev)
        assert raster._length(ev) == hist.frames[row.Index]
        cached = hist.batch([row.Index])[2][0].numpy()
        np.testing.assert_array_equal(head, cached[:len(head)])
        assert not cached[len(head):].any()
        rows.append(both)
        ratio.append(np.mean(ev[:,2]>=0))
        if (i+1)%500==0:
            print(i+1,flush=True)
    offsets = np.cumsum([0]+[len(a) for a in rows])
    np.savez_compressed(ROOT/'mass.npz',ids=table.index.to_numpy(),offsets=offsets,counts=np.concatenate(rows))
    np.savez(ROOT/'ln_ratio.npz',ids=table.index.to_numpy(),ratio=ratio)


if __name__=='__main__':
    main()
