"""Checks for the retrospective G60 validation probes."""
import unittest

import numpy as np
import torch

from scripts import cnn_context_calibration as calibration
from scripts import cnn_context_constant_probe as constant
from scripts import cnn_context_gain as gain


class ProbeTests(unittest.TestCase):
    def test_block_calibration_excludes_both_chart_families(self):
        class Pairs:
            ia, ib = np.triu_indices(20, 1)

        v = Pairs()
        families = np.repeat(np.arange(10), 2)
        all_pairs = np.stack([families[v.ia], families[v.ib]], 1)
        total = np.zeros(len(all_pairs), int)
        for fit, held in calibration.blocks(v, families, 42):
            self.assertFalse(set(all_pairs[fit].ravel()) & set(all_pairs[held].ravel()))
            total += held
        np.testing.assert_array_equal(total, np.ones_like(total))

    def test_scatter_by_chart_and_by_time(self):
        x = torch.tensor([[[1., 0.], [3., 0.]], [[4., 0.], [2., 0.]]], dtype=torch.float64)
        w = torch.tensor([[1., 3.], [1., 1.]], dtype=torch.float64)
        mu = (x*w[..., None]).sum(1)/w.sum(1)[:, None]
        ss = (x.square()*w[..., None]).sum().item()
        result = gain.decomposition(mu.numpy(), w.sum(1).numpy(), ss, 1.)
        self.assertAlmostEqual(result["time_share"], 5/ss)
        ratio = gain.relative_spread([gain.moments(x, w)])
        self.assertAlmostEqual(ratio**2, result["time_share"] + result["chart_share"])

    def test_hook_and_score_reconstruction(self):
        torch.manual_seed(417)
        m = gain.exp.Branch("G").eval()
        with torch.no_grad():
            m.gain.weight.normal_(std=.1)
            lengths = torch.tensor([2300, 5500])
            x = torch.randn(2, 20, 5500)
            raw = torch.randn(2, 12, 5500)
            p = (torch.arange(2750)[None, :]*2 < lengths[:, None]).float()
            scores, parts = m(x, raw, p, lengths, return_details=True)
            stats = {k: [] for k in ("bank", "block1", "block2", "before_tanh", "gain")}
            g = gain.capture(m, torch.zeros_like(parts["h"]), raw, lengths,
                             p.unflatten(1, (-1, 10)).sum(2), stats).float()
            torch.testing.assert_close(g, torch.tanh(m.gain(parts["m"])))
            self.assertEqual(stats["bank"][0][0].item(), 20+52)
            self.assertEqual(stats["block1"][0][0].item(), 1150+2750-700)
            z = m.project(parts["h"]).unflatten(1, (-1, 10))
            sampled = constant.score(m, parts["d"], z, g, p, lengths)
            torch.testing.assert_close(sampled, scores, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
