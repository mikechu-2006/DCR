"""One H60 direction check. Worker needs only rasterized charts and training wins."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_model import BeatSaberH60


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def atomic(path, writer):
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as handle:
        writer(handle)
    tmp.replace(path)


class Charts:
    def __init__(self, path, device):
        self.device = device
        with np.load(path) as data:
            self.length = data["length"]
            self.sparse = []
            for key in ("frame", "events"):
                ptr = data[key + "_ptr"]
                coords = data[key].astype(np.int64)
                if key == "frame":
                    # All cells were coalesced by the encoder.
                    val = data["value"]
                    coords = coords * 128 + data["channel"]
                else:
                    val = np.ones(len(coords), np.float32)
                self.sparse.append(
                    (
                        ptr,
                        torch.from_numpy(coords).to(device),
                        torch.from_numpy(val).to(device),
                    )
                )

    def batch(self, ids):
        lengths = self.length[ids]
        t = int((lengths.max() + 127) // 128 * 128)
        dense = []
        for k, (ptr, coordinates, values) in enumerate(self.sparse):
            step = t * 128 if k == 0 else t // 2
            left, right = ptr[ids], ptr[ids + 1]
            lens = right - left
            offsets = np.r_[0, np.cumsum(lens)]
            # Use cached device tensors for all sparse data. Copy just the gather indices.
            idx = np.arange(offsets[-1]) + np.repeat(left - offsets[:-1], lens)
            base = np.repeat(np.arange(len(ids)) * step, lens)
            take, shift = (
                torch.from_numpy(np.stack((idx, base))).to(self.device).unbind()
            )
            loc = coordinates.index_select(0, take) + shift
            arr = torch.zeros(len(ids) * step, device=self.device)
            arr.index_put_((loc,), values.index_select(0, take), accumulate=(k == 1))
            dense.append(arr.view(len(ids), -1))
        return (
            dense[0].view(len(ids), t, 128).transpose(1, 2).contiguous(),
            dense[1],
            torch.as_tensor(lengths, device=self.device),
        )

    def predict(self, model, ids, use_u, max_frames):
        # Sort full charts into similar length groups, preserving every frame.
        order = np.argsort(self.length[ids])[::-1]
        rows = []
        first = 0
        while first < len(order):
            longest = int(self.length[ids[order[first]]])
            count = max(1, max_frames // longest)
            batch = ids[order[first : first + count]]
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                d, u = model(*self.batch(batch), use_u=use_u)
            rows.append(torch.stack((d, u), 1))
            first += count
        return torch.cat(rows)[torch.as_tensor(np.argsort(order), device=self.device)]


def pair_loss(scores, ia, ib, y, log_beta):
    d, u = scores.unbind(1)
    var = torch.exp(2 * u)
    logits = log_beta.exp() * (d[ib] - d[ia]) * torch.rsqrt((var[ia] + var[ib]) * 0.5)
    return F.binary_cross_entropy_with_logits(logits, y)


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda" and args.memory_gib:
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory_gib * 2**30 / capacity)
        )
    out = args.out
    charts = Charts(args.data / "charts.npz", device)
    with np.load(args.data / "draws.npz") as plan:
        i, j, y, seed, n_train = (plan[k] for k in ("i", "j", "y", "seed", "n_train"))
    n_train, seed = int(n_train), int(seed)
    if not (
        0 < n_train < len(charts.length)
        and (i != j).all()
        and np.isin(y, [0, 0.5, 1]).all()
        and min(i.min(), j.min()) >= 0
        and max(i.max(), j.max()) < n_train
    ):
        raise ValueError("Invalid worker inputs")
    total = len(y)
    warm = total // 3
    cfg = dict(
        seed=seed,
        draws=total,
        add_scale_after=warm,
        model="H60",
        stem=[96] * 3,
        threshold=0.4,
        batch=args.batch,
        frames=args.frames,
        lr=args.lr,
        inputs={p: digest(args.data / p) for p in ("draws.npz", "charts.npz")},
        sources={
            p: digest(Path(p))
            for p in (
                "scripts/beatsaber_pilot.py",
                "dcr/beatsaber_model.py",
                "dcr/cnn_history.py",
                "dcr/cnn_rf_attention.py",
            )
        },
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
    )
    torch.manual_seed(seed)
    model = BeatSaberH60().to(device)
    log_beta = torch.nn.Parameter(torch.zeros((), device=device))
    params = list(model.parameters()) + [log_beta]
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in params if p.ndim > 1], weight_decay=0.01),
            dict(params=[p for p in params if p.ndim <= 1], weight_decay=0),
        ],
        lr=args.lr,
    )
    cfg["model_parameters"] = sum(p.numel() for p in model.parameters())
    print(json.dumps(cfg), flush=True)
    seen = 0
    elapsed = 0.0
    checkpoint = out / "latest.pt"
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        previous = state["config"].copy()
        if previous["device"] == "cpu" and device.type == "cuda":
            previous["device"] = cfg["device"]
        if previous != cfg:
            raise ValueError("Refusing to resume a different experiment")
        seen, elapsed = state["seen"], state["elapsed"]
        model.load_state_dict(state["model"])
        log_beta.data.copy_(state["log_beta"])
        opt.load_state_dict(state["optimizer"])
        print("resumed", seen, flush=True)
    with (out / "stages.jsonl").open("a") as log:
        print(
            json.dumps(dict(device=cfg["device"], start=seen, elapsed=elapsed)),
            file=log,
        )
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    val = np.arange(n_train, len(charts.length))
    milestones = sorted({min(2000, warm), warm, total})
    start = time.monotonic()
    last = seen
    loss_sum = 0.0
    while seen < total:
        end = min(seen + args.batch, min(m for m in milestones if m > seen))
        n = end - seen
        ids, inv = np.unique(np.r_[i[seen:end], j[seen:end]], return_inverse=True)
        ia, ib = torch.as_tensor(inv, device=device).chunk(2)
        target = torch.as_tensor(y[seen:end], device=device)
        # Short pilot: linear warmup over 3%, cosine to one tenth of peak.
        p = end / total
        lr = args.lr * min(1.0, p / 0.03) * (0.55 + 0.45 * math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        scores = charts.predict(model, ids, seen >= warm, args.frames)
        loss = pair_loss(scores, ia, ib, target, log_beta)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            log_beta.clamp_(math.log(0.05), math.log(5.0))
        seen = end
        loss_sum += loss.item() * n
        if (
            seen - last >= (32 if device.type == "cpu" else 500)
            or seen in milestones
            or seen == args.batch
        ):
            print(
                json.dumps(
                    dict(
                        seen=seen,
                        seconds=round(elapsed + time.monotonic() - start, 2),
                        loss=loss_sum / (seen - last),
                        lr=lr,
                        beta=log_beta.exp().item(),
                        grad=norm.item(),
                        max_mib=(
                            round(torch.cuda.max_memory_allocated() / 2**20)
                            if device.type == "cuda"
                            else 0
                        ),
                    )
                ),
                flush=True,
            )
            last = seen
            loss_sum = 0.0
        if seen in milestones:
            model.eval()
            with torch.no_grad():
                pred = (
                    charts.predict(model, val, seen > warm, args.frames).cpu().numpy()
                )
            model.train()
            if not np.isfinite(pred).all():
                raise FloatingPointError("Invalid predictions")
            atomic(
                out / f"val_{seen}.npz",
                lambda f: np.savez(f, d=pred[:, 0], u=pred[:, 1]),
            )
            print("validation predictions", seen, len(pred), flush=True)
        handoff = args.yield_file and args.yield_file.exists()
        interval = 128 if device.type == "cpu" else 2500
        if (
            handoff
            or seen in milestones
            or seen // interval != (seen - n) // interval
            or seen == args.batch
        ):
            state = dict(
                config=cfg,
                seen=seen,
                elapsed=elapsed + time.monotonic() - start,
                model=model.state_dict(),
                log_beta=log_beta.detach(),
                optimizer=opt.state_dict(),
            )
            atomic(checkpoint, lambda f: torch.save(state, f))
        if handoff and seen < total:
            print("saved for GPU handoff", seen, flush=True)
            return
    print("complete", seen, "checkpoint", digest(checkpoint), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--data", type=Path, default=Path("worker"))
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--frames", type=int, default=180000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--memory-gib", type=float, default=0.0)
    parser.add_argument("--yield-file", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)
