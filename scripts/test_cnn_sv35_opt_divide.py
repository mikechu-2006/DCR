"""Exercise the short-budget LR intervention and its audit without a GPU."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_opt_divide_summary as analysis

run = analysis.run


class DivideTests(unittest.TestCase):
    def test_displacement(self):
        layer = torch.nn.Linear(2, 1)
        layer.register_buffer("ignored", torch.ones(3))
        final = {"local.weight": layer.weight + 3, "local.bias": layer.bias - 4}
        self.assertAlmostEqual(
            analysis.displacement(layer, final, "local."), np.sqrt(34), places=5
        )

    def test_partitions_are_nested(self):
        plan = [([j], np.arange(2)) for j in range(411)]
        sha = run.job.train.plan_digest(plan)
        ctx = (None, None, None, plan, None, dict(seed=0))
        with (
            patch.object(
                run.job.base, "schedules", return_value=[((137, 274), (411, 822))]
            ),
            patch.object(
                run.job.p4, "manifest", return_value=dict(plans={"0": dict(sha256=sha)})
            ),
        ):
            for k in (1, 3, 9, 27):
                parts = run.partition(ctx, k)
                self.assertEqual(sum(len(a) + len(b) for a, b in parts), len(plan))
                for j, (a, b) in enumerate(parts):
                    self.assertEqual([r[0][0] for r in a], list(range(j, 137, k)))
                    self.assertEqual([r[0][0] for r in b], list(range(137 + j, 411, k)))
            with self.assertRaises(ValueError):
                run.partition(ctx, 2)
            plan[0][1][0] = 40
            with self.assertRaises(ValueError):
                run.partition(ctx, 27)

    def test_same_relative_schedule(self):
        for k in (3, 9, 27):
            for stage, total, end in (("warm", 1772, 0.1), ("joint", 3554, 0.01)):
                n = total // k
                fixed = np.array([run.rate(stage, i, n, k, "fixed") for i in range(n)])
                high = np.array([run.rate(stage, i, n, k, "sqrt") for i in range(n)])
                self.assertAlmostEqual(high.max(), np.sqrt(k))
                self.assertAlmostEqual(fixed[-1], end)
                np.testing.assert_allclose(high, np.sqrt(k) * fixed, rtol=1e-14)
                full = np.array(
                    [run.rate(stage, i, total, 1, "fixed") for i in range(total)]
                )
                self.assertLess(abs((high @ high) / (full @ full) - 1), 0.04)

    def test_trace(self):
        def step(model, opt, *args):
            opt.zero_grad()
            loss = model(torch.ones(1, 2)).square().sum()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return float(loss.detach()), float(norm)

        with (
            TemporaryDirectory() as tmp,
            patch.object(run.job, "DEVICE", torch.device("cpu")),
            patch.object(run.job, "runtime", return_value={}),
            patch.object(run.job, "snapshot", return_value=({}, {"val": {}})),
            patch.object(run.job.train, "train_step", step),
            redirect_stdout(StringIO()),
        ):
            path = Path(tmp)
            cfg = dict(
                rule="sqrt", members=27, stage="joint", steps=131, pairs=262, seed=0
            )
            m = torch.nn.Linear(2, 1)
            optimizer = run.job.train.optimizer_for(m, "joint")
            for _ in range(2):
                run.fit((None,), m, optimizer, path, cfg, [None] * 131)
            self.assertEqual(analysis.trace(path, cfg)["steps"], 131)
            with (path / "updates.csv").open("a") as log:
                log.write("132,1,1,1\n")
            with self.assertRaises(ValueError):
                analysis.trace(path, cfg)


if __name__ == "__main__":
    unittest.main()
