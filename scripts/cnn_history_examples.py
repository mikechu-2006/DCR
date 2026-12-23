"""Investigate high-influence validation charts chosen after the pooling comparison."""
from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import _rasterize  # noqa: E402
from dcr.cnn_history_train import dump  # noqa: E402
from scripts.cnn_history_memory_probe import validation  # noqa: E402
from scripts.cnn_history_groups import references  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_history"
EXP = RUN / "explore"


def incidence(val, pos, values):
    left, right = val.ia == pos, val.ib == pos
    a = np.where(left, 1 - values, values)
    return float(np.average(a[left | right], weights=val.weight[left | right]))


@torch.no_grad()
def main():
    selected = json.loads((EXP / "pool_groups_seed0.json").read_text())
    val = validation(legacy=True)
    table = pd.read_csv(EXP / "pool_cpu/0/joint/E.csv", index_col=0).loc[val.ids]
    ref, _ = references(val)
    prob = {}
    for key, vec in [("original", table.original), ("linear", table["p1_0.01"]),
                     ("T16", ref.dcr_16_s0), ("T60", ref.dcr_60_endpoint_s0)]:
        beta = val.evaluate(vec.to_dict())["beta"]
        prob[key] = expit(beta * (vec.to_numpy()[val.ib] - vec.to_numpy()[val.ia]))
    state = torch.load(RUN / "0/joint/E/final.pt", map_location="cpu", weights_only=True)
    model = CNNHistory("E", 0, 512).eval()
    model.load_state_dict(state["model"])
    results = {}
    for i in selected["arms"]["E"]["exclude"]["gain"]["removed"]:
        path = ROOT / "data/osu_cache" / f"{i}.osu"
        x, hist, mass = _rasterize(path)
        length = x.shape[-1]
        frames = ((length + 19) // 20) * 20
        data = [F.pad(torch.tensor(arr, dtype=torch.float32)[None], (0, n-arr.shape[-1]))
                for arr, n in [(x, frames), (hist, frames), (mass, frames//2)]]
        d, info = model(*data, torch.tensor([length]), return_details=True)
        if abs(d.item() - table.loc[i, "original"]) > 1e-4:
            raise ArithmeticError("Non-reproducing chart score")
        p = data[2][0].numpy()
        r = info["r"][0].numpy()
        w = info["w"][0].numpy()
        b = int(np.convolve(w, np.ones(50), mode="valid").argmax())
        w1 = p * (r > table.loc[i, "p1_0.01"])
        w1 = w1 / w1.sum()
        idx = val.pos[i]
        mask = (val.ia == idx) | (val.ib == idx)
        row = dict(title=re.search(r"(?m)^Title:(.*)", path.read_text(errors="replace"))[1].strip(),
                   seconds=length / 100, notes=int(p.sum()), max_grad=float(w.max()),
                   start_1s=b/50, notes_1s=int(p[b:b+50].sum()), peak_1s_mass=float(w[b:b+50].sum()),
                   linear_mass_same_1s=float(w1[b:b+50].sum()),
                   active_tokens=int((w > 0).sum()), linear_active_tokens=int((w1 > 0).sum()),
                   pairs=int(mask.sum()), validation_pair_share=float(val.weight[mask].sum()/val.weight.sum()),
                   lower_acc=incidence(val, idx, val.y),
                   predicted={k: incidence(val, idx, v) for k, v in prob.items()})
        results[i] = row
        print(i, row, flush=True)
    dump(EXP / "examples.json", results)


if __name__ == "__main__":
    main()
