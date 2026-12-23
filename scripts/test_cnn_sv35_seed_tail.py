"""Regression checks for terminal rates, shared Adam moments and train averaging."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_seed_tail as run, cnn_sv35_seed_pool_train as pool

job = run.job


class TailTests(unittest.TestCase):
    def test_schedule(self):
        for n in (3554, 3547, 3544):
            k = round(0.75 * n)
            for stage, end in run.FLOORS.items():
                a, b = [
                    np.array([run.rate(stage, arm, i, n) for i in range(n)])
                    for arm in run.BRANCHES
                ]
                np.testing.assert_array_equal(a[:k], b[:k])
                self.assertAlmostEqual(a[-1], end)
                self.assertAlmostEqual(b[-1], end / 10)
                self.assertTrue((np.diff(b[k - 1 :]) < 0).all())
                self.assertTrue((b[k:] < a[k:]).all())
                self.assertAlmostEqual((a - b).sum(), 0.45 * end * (n - k + 1))

    def test_real_adam_fork_without_preexisting_directories(self):
        def init():
            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(0.7)
            return model, job.train.optimizer_for(model, "joint")

        def step(model, opt, cache, item, device, frames):
            opt.zero_grad()
            loss = (model.weight - item[0][0]).square().sum()
            loss.backward()
            opt.step()
            return float(loss.detach()), 0.0

        def snap(ctx, model, dest, include_train):
            return {}, dict(state=job.rf.old.state_digest(model), val={})

        plan = [([i % 3],) for i in range(12)]
        n = len(plan)
        cfg = dict(seed=0, stage="joint", steps=n, fork=run.cut(n), origin_steps=0)
        with (
            TemporaryDirectory() as tmp,
            patch.object(run, "prepare", return_value=(*init(), plan, cfg)),
            patch.object(job, "DEVICE", torch.device("cpu")),
            patch.object(job, "runtime", return_value={"device": "cpu"}),
            patch.object(job.train, "train_step", step),
            patch.object(job, "snapshot", snap),
            patch("builtins.print"),
        ):
            dest = Path(tmp) / "new"
            run.run((None,), "joint", dest)
            for arm in run.BRANCHES:
                cp = torch.load(dest / arm / "latest.pt", weights_only=True)
                self.assertEqual(
                    cp["config"]["fork_sha"],
                    job.train.digest(dest / "prefix/latest.pt"),
                )
                model, opt = init()
                for i, item in enumerate(plan):
                    for group in opt.param_groups:
                        group["lr"] = group["base_lr"] * run.rate("joint", arm, i, n)
                    step(model, opt, None, item, None, None)
                torch.testing.assert_close(
                    cp["model"], model.state_dict(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    cp["optimizer"], opt.state_dict(), rtol=0, atol=0
                )

    def test_average_and_leave_one_out(self):
        obj = pool.Comparisons(
            np.array([0, 1]),
            np.array([1, 2]),
            np.array([0.0, 1.0]),
            np.array([1.0, 3.0]),
        )
        x = np.array([[0.1, 0.0, 0.3], [0.5, -0.1, 0.9], [0.2, -0.2, 0.3]])
        center = x.mean(0)
        other = x[1:].mean(0)
        values = pool.compare(obj, x[0], center, other)
        self.assertAlmostEqual(values["gain"], values["gain_loo"] + values["add_back"])
        np.testing.assert_allclose(x[0] + 1.5 * (center - x[0]), other)
        eps = 1e-5
        losses = [obj.loss_gradient(x[0] + t * (center - x[0]))[0] for t in (-eps, eps)]
        self.assertAlmostEqual(values["d_start"], (losses[1] - losses[0]) / (2 * eps))


if __name__ == "__main__":
    unittest.main()
