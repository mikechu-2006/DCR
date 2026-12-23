"""CPU checks for paired, frozen M gradient traces."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_oracle_grad as grad


class OracleGradientTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(1, 4, bias=False)
        self.model.weight.data.copy_(torch.tensor([[0.2], [0.1], [-0.5], [0.0]]))
        self.cache = SimpleNamespace(frames={0: 53, 1: 20, 2: 25, 3: 41})
        self.hard = (
            [2, 0, 3, 1],
            np.array([0, 1, 1, 2]),
            np.array([1, 2, 3, 3]),
            np.array([0.0, 1.0, 0.5, 0.0], np.float32),
            np.array([0.2, 0.1, 0.4, 0.3], np.float32),
        )
        self.soft = grad.run.relabel(
            self.hard,
            "soft",
            {0: -0.2, 1: -0.3, 2: 0.3, 3: 0.7},
            dict.fromkeys(range(4), True),
        )
        self.device = torch.device("cpu")

    @staticmethod
    def forward(model, cache, ids, device, frozen=None):
        return 8 * model.weight[ids, 0]

    def test_agrees_with_two_training_steps_and_replay(self):
        model = self.model
        start = model.weight.detach().clone()
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        for cap, replay in ((1000, False), (60, True)):
            with (
                patch.object(grad.job.rf, "MAX_FRAMES", cap),
                patch.object(grad.job.train, "forward", side_effect=self.forward) as f,
            ):
                paired, used = grad.gradients(
                    model, self.cache, self.hard, self.soft[3], self.device
                )
                self.assertEqual(used, replay)
                batches = list(
                    grad.job.train.groups(self.hard[0], self.cache.frames, cap)
                )
                self.assertEqual(f.call_count, (3 if replay else 1) * len(batches))
                self.assertIsNone(model.weight.grad)
                for label, item in (("hard", self.hard), ("soft", self.soft)):
                    raw, post, norm = paired[label]
                    with patch.object(
                        torch.nn.utils,
                        "clip_grad_norm_",
                        return_value=torch.tensor(0.0),
                    ):
                        grad.job.train.train_step(
                            model, opt, self.cache, item, self.device, cap
                        )
                        np.testing.assert_allclose(
                            raw, model.weight.grad.flatten().numpy()
                        )
                    _, expected = grad.job.train.train_step(
                        model, opt, self.cache, item, self.device, cap
                    )
                    self.assertAlmostEqual(norm, expected)
                    self.assertGreater(norm, 1.0)
                    np.testing.assert_allclose(
                        post, model.weight.grad.flatten().numpy()
                    )
        torch.testing.assert_close(start, model.weight, rtol=0, atol=0)

    def test_online_trace(self):
        vectors = np.random.default_rng(5).normal(size=(17, 8))
        moments = grad.Moments()
        for v in vectors:
            moments.add(v)
        summary = moments.stats()
        self.assertAlmostEqual(summary["variance"], np.trace(np.cov(vectors.T)))
        self.assertAlmostEqual(summary["mean_norm"], np.linalg.norm(vectors.mean(0)))
        self.assertAlmostEqual(summary["rms"] ** 2, (vectors**2).sum(1).mean())

    def test_fallback_preserves_matched_batches(self):
        hard = [self.hard, self.soft, self.hard]
        soft = [self.soft] * 3
        original = grad.gradients

        def simulate_oom(*args, **kwargs):
            if not kwargs.get("force_replay"):
                raise torch.cuda.OutOfMemoryError
            return original(*args, **kwargs)

        with (
            patch.object(grad.job.train, "forward", self.forward),
            patch.object(grad, "gradients", simulate_oom),
            patch.object(torch.cuda, "empty_cache"),
        ):
            out = grad.measure(self.model, self.cache, hard, soft, self.device)
            self.assertEqual(out["oom_retries"], [0, 1, 2])
            self.assertEqual(out["replay_batches"], [0, 1, 2])
            for key in ("variance", "clipped_variance"):
                self.assertGreater(out["stats"]["hard"][key], 0)
                self.assertEqual(out["stats"]["soft_over_hard"][key], 0)
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                grad.measure(
                    self.model,
                    self.cache,
                    [self.hard],
                    [(*self.soft[:4], self.soft[4] * 0.1)],
                    self.device,
                )


if __name__ == "__main__":
    unittest.main()
