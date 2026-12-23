"""Reference checks for irregular time kernels, masks, and C2 event scores."""
import unittest

import numpy as np
import torch

from dcr.cnn_sv35_relative import (
    HALO_MS, TAPS_MS, RelativeNoSV, attend, boundaries, encode, event_features, time_conv,
)
from dcr.cnn_rf_attention import _rotate

STATS = dict(mean=[0.] * 20, std=[1.] * 20)
EVENTS = np.array([[1, 0, 200], [1, 2, -1], [17, 3, -1], [42, 3, -1], [120, 1, 400],
                   [141, 2, -1], [180, 3, -1], [400, 0, 571], [421, 1, -1]], np.int32)


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_events(self):
        times, mass, x = event_features(EVENTS)
        self.assertEqual(len(times), 10)
        self.assertEqual(mass[0], 2)
        self.assertEqual(mass[-1], 0)
        self.assertEqual(mass.sum(), len(EVENTS))
        np.testing.assert_equal(x[times == 400, 4:8], [[1, 0, 0, 0]])
        np.testing.assert_equal(x[times == 400, 8:12], [[0, 1, 0, 0]])
        dt = times[None, :] - times[:, None]
        naive = np.stack([np.maximum(0., 1. - abs(dt - offset) / 50) @ x
                          for offset in TAPS_MS], axis=1)
        packed, p = encode(EVENTS)
        np.testing.assert_equal(p, mass)
        np.testing.assert_allclose(packed[:, 1:].reshape(-1, 5, 12), naive, atol=1e-6)

    def test_shift_and_mirror(self):
        packed, p = encode(EVENTS)
        for dt in range(20):
            y = EVENTS.copy()
            y[:, 0] += dt
            y[y[:, 2] >= 0, 2] += dt
            a, b = encode(y)
            np.testing.assert_equal(a, packed)
            np.testing.assert_equal(b, p)
        y = EVENTS.copy()
        y[:, 1] = 3 - y[:, 1]
        v = torch.from_numpy(np.stack([packed, encode(y)[0]])).double()
        for arm in ("M", "H60"):
            net = RelativeNoSV(arm, 0, STATS).double()
            if net.attention:
                with torch.no_grad():
                    net.attention.out.tied.weight.normal_(std=.05)
                    net.attention.ffn[-1].tied.weight.normal_(std=.05)
            scores, detail = net(v, torch.zeros(2), torch.tensor(np.stack([p, p])),
                                 torch.full((2,), len(p)), return_details=True)
            for values in scores, detail["r"]:
                torch.testing.assert_close(values[0], values[1], rtol=0., atol=1e-11)
            scores.sum().backward()
            self.assertTrue(all(torch.isfinite(a.grad).all() for a in net.parameters()))

    def test_box_convolution(self):
        torch.manual_seed(0)
        t = torch.tensor([[0, 20, 21, 40, 41, 90], [0, 10, 39, 45, 0, 0]])
        valid = torch.arange(6)[None, :] < torch.tensor([[6], [4]])
        h = (torch.randn(2, 6, 3, dtype=torch.float64) * valid[..., None]).requires_grad_()
        idx, bounds = boundaries(t, valid, [20, 40])
        dt = t[:, None, :] - t[:, :, None]
        for size in (3, 5):
            layer = torch.nn.Conv1d(3, 5, size).double()
            actual = time_conv(layer, h, idx, bounds, 40, size == 5)
            bucket = torch.sign(dt) * ((dt.abs() + 19) // 20 if size == 5 else 1)
            wanted = layer.bias + sum(
                (((bucket == k - size // 2) & (dt.abs() <= 40)).double() @ h)
                @ layer.weight[:, :, k].T for k in range(size))
            torch.testing.assert_close(actual[valid], wanted[valid])
            a, b = [torch.autograd.grad(y[valid].sum(), h)[0] for y in (actual, wanted)]
            torch.testing.assert_close(a[valid], b[valid])

    def test_attention_blocks(self):
        torch.manual_seed(2)
        layer = RelativeNoSV("H60", 0, STATS).attention.double()
        with torch.no_grad():
            layer.out.tied.weight.normal_(std=.05)
        n = 544
        h = torch.randn(2, n, 96, dtype=torch.float64, requires_grad=True)
        t = (torch.arange(n)[None, :] * 60).expand(2, n)
        valid = torch.arange(n)[None, :] < torch.tensor([[n], [217]])
        actual = attend(layer, h, t, valid)
        q, k, v = layer.qkv(layer.norm1(h)).view(2, n, 3, 4, 24).unbind(2)
        theta = t.float()[:, :, None, None] * (layer.freq / 20)
        q, k = (_rotate(a, theta.cos(), theta.sin()).transpose(1, 2) for a in (q, k))
        mask = ((t[:, None, :] - t[:, :, None]).abs() <= HALO_MS) & valid[:, None]
        mask[:, :, 0] |= ~valid
        weights = (q @ k.transpose(-1, -2) / 24**.5).masked_fill(~mask[:, None], -torch.inf)
        a = (weights.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2).flatten(2)
        u = (h + layer.out(a)) * valid[..., None]
        wanted = (u + layer.ffn(u)) * valid[..., None]
        torch.testing.assert_close(actual, wanted)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), h)[0],
                                   torch.autograd.grad(wanted.sum(), h)[0])


if __name__ == "__main__":
    unittest.main()
