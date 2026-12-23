from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_seed_batch as ab


class Accumulation(unittest.TestCase):
    def test_exact_one_update(self):
        x = torch.tensor([[0.0, 0.0], [10.0, 2.0], [1.0, -12.0]])
        cache = SimpleNamespace(frames={i: 10 for i in range(3)})
        members = [
            (
                [0, 1, 2],
                np.array([0]),
                np.array([i]),
                np.array([y], np.float32),
                np.ones(1, np.float32),
            )
            for i, y in [(1, 0.0), (2, 0.0), (1, 1.0), (1, 0.0)]
        ]

        def forward(model, cache, g, *args):
            return model(x[g]).flatten()

        for count in (1, 2, 3, 4):
            a = torch.nn.Linear(2, 1, bias=False)
            b = torch.nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                a.weight.zero_()
            b.load_state_dict(a.state_dict())
            with patch.object(ab.job.train, "forward", forward):
                loss, norm = ab.accumulated_step(
                    a,
                    torch.optim.SGD(a.parameters(), lr=0.2),
                    cache,
                    members[:count],
                    "cpu",
                    1000,
                )
            opt = torch.optim.SGD(b.parameters(), lr=0.2)
            scores = b(x).flatten()
            ref = torch.stack(
                [
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        scores[j] - scores[i], torch.from_numpy(y)
                    )
                    for _, i, j, y, _ in members[:count]
                ]
            ).mean()
            ref.backward()
            size = torch.nn.utils.clip_grad_norm_(b.parameters(), 1.0)
            opt.step()
            torch.testing.assert_close(a.weight, b.weight)
            self.assertAlmostEqual(norm, size.item(), places=5)
            self.assertAlmostEqual(loss, ref.item(), places=5)


if __name__ == "__main__":
    unittest.main()
