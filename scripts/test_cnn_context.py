"""Boundary and gradient checks for the independent CNN context prototype."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_context import ContextCNN, ContextReader  # noqa: E402
from dcr.cnn_history import square_threshold  # noqa: E402


class TestContext(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_history_support_and_horizon(self):
        reader = ContextReader(16)
        h = torch.randn(1, 1200, 96, requires_grad=True)
        raw = torch.randn(1, 12, 2400, requires_grad=True)
        out = reader(h, raw, torch.tensor([2400]))
        # At t=20 the memory writer may read exactly [4,17) seconds.
        local, grad = torch.autograd.grad(out[0, 100].square().sum(), (h, raw))
        support = torch.nonzero(grad.abs().sum(1)[0]).flatten()
        self.assertEqual(support.tolist(), list(range(400, 1700)))
        self.assertEqual(torch.nonzero(local.abs().sum(-1)[0]).flatten().tolist(), list(range(1000, 1010)))
        self.assertFalse(out[:, :35].any())
        reader.horizon = 60
        extended = reader(h, raw, torch.tensor([2400]))
        full_grad, = torch.autograd.grad(extended[0, 100].square().sum(), (raw,))
        self.assertGreater(full_grad[..., :400].abs().sum().item(), 0)
        self.assertFalse(full_grad[..., 1700:].any())

    def test_chunked_attention_matches_dense(self):
        raw = torch.randn(1, 12, 12500)
        features = torch.randn(1, 6250, 96)
        lengths = torch.tensor([12481])
        for horizon in (16, 60, None):
            reader = ContextReader(horizon)
            torch.nn.init.normal_(reader.age_bias.weight, std=.15)
            pooled = features.unflatten(1, (625, 10)).mean(2)
            # The last bucket contains just the frame at 124.80 s.
            pooled[:, -1] = features[:, -10]
            q = reader.query(pooled)
            dense = reader.read(q, reader.write(raw), 0, 0, lengths)
            actual = reader(features, raw, lengths)
            torch.testing.assert_close(actual, dense, rtol=2e-5, atol=2e-6)
            grads = [torch.autograd.grad(out.square().mean(), reader.age_bias.weight)[0]
                     for out in (dense, actual)]
            torch.testing.assert_close(*grads, rtol=2e-5, atol=2e-6)

    def test_identity_then_gradient_flow(self):
        model = ContextCNN()
        scale = .1
        x = torch.randn(2, 20, 1400)
        raw = torch.randn(2, 12, 1400)
        mass = torch.zeros(2, 700)
        mass[:, 500:650] = 1.
        lengths = torch.tensor([1312, 1400])
        base = square_threshold(model.local(x, lengths)[1], mass, scale**2)[0]
        score = model(x, raw, mass, lengths)
        torch.testing.assert_close(base, score, rtol=0, atol=0)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            a, b = model(x, raw, mass, lengths).unbind()
            torch.nn.functional.softplus(a-b).backward()
            self.assertGreater(model.gain.weight.grad.norm().item(), 0)
            opt.step()
        for w in (model.history.writer[0].weight, model.history.layers[0].key.weight,
                  model.history.layers[0].value.weight, model.history.age_bias.weight):
            self.assertTrue(torch.isfinite(w.grad).all())
            self.assertGreater(w.grad.norm().item(), 0)

    def test_padding_and_no_history(self):
        model = ContextCNN(fixed_query=True, use_age=False)
        torch.nn.init.normal_(model.gain.weight, std=.1)
        x = torch.randn(3, 20, 1620)
        raw = torch.randn(3, 12, 1620)
        lengths = torch.tensor([111, 1261, 1611])
        p = (torch.arange(810) * 2 < lengths[:, None]).float()
        _, info = model(x, raw, p, lengths, return_details=True)
        self.assertFalse(info["s"][0].any())
        self.assertGreater(info["s"][1].abs().sum().item(), 0)
        for i, n in enumerate(lengths.tolist()):
            stop = (n+19)//20*20
            _, ref = model(x[i:i+1, :, :stop], raw[i:i+1, :, :stop], p[i:i+1, :stop//2],
                           lengths[i:i+1], return_details=True)
            torch.testing.assert_close(info["r"][i, :stop//2], ref["r"][0], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
