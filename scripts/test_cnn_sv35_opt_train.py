"""Control the schedule, parameter averaging, and restart behavior on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_opt_train as run, cnn_sv35_opt_summary as analysis


class OptimizationTests(unittest.TestCase):
    def test_rates(self):
        for n in (3554, 3547, 3544, 2311, 2306, 2307, 1185, 1184):
            k = run.tail.cut(n)
            for arm in run.DECAYS:
                rates = [run.schedule(arm, i, n) for i in range(1, n + 1)]
                self.assertEqual(
                    rates[:k], [run.tail.lr.original(i, n) for i in range(k)]
                )
                self.assertAlmostEqual(rates[-1], 0.1 if arm == "flat" else 0.01)
                self.assertTrue(np.all(np.diff(rates[k:]) <= 0.0))
                if arm == "flat":
                    self.assertEqual(rates[k:], [0.1] * (n - k))

    def test_decay_groups(self):
        m = run.job.base.NoSV("H60", 0, dict(mean=[0.0] * 20, std=[1.0] * 20))
        for wd in (0.0, 0.01, 0.3):
            opt = run.job.train.optimizer_for(m, "joint")
            run.set_decay(opt, wd)
            decay = {
                p: g["weight_decay"] for g in opt.param_groups for p in g["params"]
            }
            for name, p in m.named_parameters():
                self.assertEqual(
                    decay[p], 0.0 if name.endswith("bias") or ".norm." in name else wd
                )
            self.assertEqual(decay[m.od_slope], wd)
            self.assertEqual(decay[m.attention.norm1.weight], wd)

    def test_weights_and_restart(self):
        model = torch.nn.Linear(2, 1).double()
        n = 3554
        conf = run.averaging(n)
        avg = run.Averages(model, conf)
        for step in range(conf["start"], n + 1):
            model.weight.data.fill_(step)
            model.bias.data.fill_(step**2)
            avg.update(step)
            if step in (conf["start"], conf["start"] + 1, 3100, 3500):
                checkpoint = {
                    k: {p: v.clone() for p, v in ps.items()}
                    for k, ps in avg.values.items()
                }
                avg = run.Averages(model, conf)
                avg.restore(checkpoint, step)
        t = np.arange(conf["start"] + 1, n + 1, dtype=np.float64)
        beta = 2.0 ** (-1.0 / conf["half_life"])
        w = (1.0 - beta) * beta ** (n - t)
        w[0] = beta ** (n - t[0])
        snapshots = np.array(conf["swa_steps"], dtype=float)
        self.assertEqual(len(set(snapshots)), 16)
        self.assertEqual(snapshots[-1], n)
        for k, p in (("weight", 1), ("bias", 2)):
            for kind, expected in (("ema", w @ (t**p)), ("swa", np.mean(snapshots**p))):
                np.testing.assert_allclose(avg.values[kind][k], expected, rtol=1e-11)
        with self.assertRaises(ValueError):
            avg.restore({}, n)

    def test_restart_with_optimizer(self):
        # A checkpoint at the start of averaging must replay the same future.
        def init():
            m = torch.nn.Linear(1, 1)
            m.weight.data.fill_(0.5)
            m.bias.data.zero_()
            return m, run.job.train.optimizer_for(m, "joint")

        def step(model, opt, cache, item, device, frames):
            opt.zero_grad()
            y = model(torch.tensor([[item / 350.0]]))
            loss = (y - item % 3).square().sum()
            loss.backward()
            opt.step()
            return float(loss.detach()), 0.0

        def fit(folder):
            model, opt = init()
            n = 350
            cfg = dict(
                arm="base", seed=0, steps=n, pairs=n, offset=0, average=run.averaging(n)
            )
            run.fit((None,), model, opt, list(range(n)), cfg, folder, "cpu")
            state = torch.load(
                folder / "latest.pt", map_location="cpu", weights_only=True
            )
            analysis.validate_optimizer(state, opt, n, 0.01)
            return state

        def interrupted(*args):
            if args[3] == 277:
                raise RuntimeError("test interruption")
            return step(*args)

        with (
            TemporaryDirectory() as a,
            TemporaryDirectory() as b,
            patch.object(run.job, "finish"),
            patch("builtins.print"),
            patch.object(run.job.train, "train_step", step),
        ):
            with (
                patch.object(run.job.train, "train_step", interrupted),
                self.assertRaisesRegex(RuntimeError, "test interruption"),
            ):
                fit(Path(a))
            resumed, expected = fit(Path(a)), fit(Path(b))
            m, _ = init()
            for kind in run.OUTPUTS:
                x, y = [analysis.state_for(cp, m, kind) for cp in (resumed, expected)]
                for p in x:
                    torch.testing.assert_close(x[p], y[p], atol=0, rtol=0)

    def test_decision(self):
        row = dict(
            oof_delta_0=-0.001,
            oof_delta_1=-0.001,
            oof_delta_2=0.0002,
            delta=-0.0006,
            account_hi=-1.0e-5,
            max=-0.0002,
        )
        self.assertTrue(analysis.decision(row))
        for field, value in (
            ("account_hi", 0.0),
            ("max", 0.0),
            ("delta", -0.00049),
            ("oof_delta_1", 0.0),
        ):
            self.assertFalse(analysis.decision({**row, field: value}))


if __name__ == "__main__":
    unittest.main()
