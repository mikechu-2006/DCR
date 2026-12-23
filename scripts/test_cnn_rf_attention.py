"""Unit and accelerator checks for the symmetric CNN Transformer window."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_rf_attention import RawAttention, _chunked, _flash  # noqa: E402


def dense(q, k, v, valid, radius):
    """Small independent reference. Invalid queries have no output or gradient."""
    t = q.size(1)
    pos = torch.arange(t, device=q.device)
    legal = (pos[:, None] - pos).abs() <= radius
    legal = legal & valid[:, None, :]
    # Give discarded queries one finite logit even beyond the end of short charts.
    legal[:, :, 0] |= ~valid
    logits = torch.einsum("bihd,bjhd->bhij", q, k) * 24**-.5
    w = logits.masked_fill(~legal[:, None], -torch.inf).softmax(-1)
    a = torch.einsum("bhij,bjhd->bihd", w, v)
    return a.masked_fill(~valid[..., None, None], 0.)


def project(fn, inputs, valid, radius, upstream):
    y = fn(*inputs, valid, radius)
    return (y.detach(), *torch.autograd.grad(y, inputs, upstream))


class AttentionTest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.default_generator.manual_seed(71)
        self.h = torch.randn(3, 49, 96)
        self.x = torch.randn(3, 20, 98)
        self.lengths = torch.tensor([98, 67, 1])
        self.valid = 2 * torch.arange(49)[None] < self.lengths[:, None]
        self.model = RawAttention(7, True, torch.arange(20)/20, torch.arange(1, 21)/20)

    def test_padding_and_original_channel_order(self):
        m, x, n = self.model, self.x.clone(), self.lengths
        x.masked_fill_(torch.arange(98)[None, None] >= n[:, None, None], float("nan"))
        raw = m.raw_features(x, n)
        self.assertEqual(raw.shape, self.h.shape)
        self.assertFalse(raw[..., 40:].count_nonzero())
        self.assertFalse(raw[~self.valid].count_nonzero())
        self.assertFalse(raw[1, 33, 20:].count_nonzero())
        for t in (0, 1, 66):
            start = t % 2 * 20
            expected = ((x[1, :, t] - m.mean) / m.std) * (96/40)**.5
            torch.testing.assert_close(raw[1, t//2, start:start+20], expected)
        self.assertTrue({"mean", "std"} <= set(m.state_dict()))
        with self.assertRaises(ValueError):
            RawAttention(7, True, [0.]*15, [1.]*15)
        floor = RawAttention(7, True, [0.]*20, [0.]*20)
        torch.testing.assert_close(floor.std, torch.full_like(floor.std, 1e-6))

    def test_identity_then_gradient_flow(self):
        m, h, x = self.model, self.h, self.x.requires_grad_()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 74784)
        optimizer = torch.optim.SGD(m.parameters(), lr=.01)
        y = m(h, x, self.lengths)
        torch.testing.assert_close(y, h*self.valid[..., None], atol=0, rtol=0)
        y.square().mean().backward()
        self.assertTrue(m.out.weight.grad.count_nonzero())
        self.assertTrue(m.ffn[-1].weight.grad.count_nonzero())
        self.assertFalse(m.qkv.weight.grad.count_nonzero())
        optimizer.step()
        optimizer.zero_grad()
        m(h, x, self.lengths).square().mean().backward()
        self.assertTrue(m.qkv.weight.grad.count_nonzero())
        self.assertTrue(x.grad[:, 19].count_nonzero())
        self.assertFalse(x.grad[1, :, 67:].count_nonzero())
        m.use_raw = False
        torch.testing.assert_close(m(h, None, self.lengths), m(h, x, self.lengths))
        self.assertFalse(torch.equal(m(h, None, self.lengths), y))

    def test_chunk_vs_dense_with_gradients(self):
        for radius in (1, 12, 71):
            inputs = tuple(torch.randn(3, 49, 4, 24, dtype=torch.float64, requires_grad=True)
                           for _ in range(3))
            upstream = torch.randn_like(inputs[0])
            ref = project(dense, inputs, self.valid, radius, upstream)
            actual = project(lambda *a: _chunked(*a, chunk=8), inputs, self.valid, radius, upstream)
            for y, expected in zip(actual, ref, strict=True):
                torch.testing.assert_close(y, expected, rtol=1e-10, atol=1e-10)

    def test_rope_and_strict_window(self):
        m, h, x = self.model.double(), self.h.double().requires_grad_(), self.x.double().requires_grad_()
        n = self.lengths
        torch.nn.init.normal_(m.out.weight)
        torch.nn.init.normal_(m.ffn[-1].weight)
        q, k, _, valid, z = m._prepare(h, x, n)
        expected = (m.norm1(h) + m.raw_features(x, n))*2**-.5
        torch.testing.assert_close(z[valid], expected[valid])
        # In one frequency pair, both Q and K rotate by position radians.
        for i, y in enumerate([q, k]):
            source = m.qkv(z)[0, 20, 96*i:96*i+2]
            rot = torch.polar(torch.tensor(1., dtype=torch.double), torch.tensor(20., dtype=torch.double))
            torch.testing.assert_close(torch.view_as_complex(y[0, 20, 0, :2]),
                                       torch.view_as_complex(source)*rot)
        y = m(h, x, n)
        y[0, 20, 0].backward()
        for tensor, stride in [(h.grad.transpose(1, 2), 1), (x.grad, 2)]:
            affected = tensor[0].abs().sum(0).nonzero().flatten()
            self.assertEqual(affected.tolist(), list(range(13*stride, 28*stride)))
            self.assertFalse(tensor[1:].count_nonzero())
        for j in range(3):
            frames = int(n[j])
            tokens = (frames+1)//2
            cropped = m(h[j:j+1, :tokens], x[j:j+1, :, :2*tokens], n[j:j+1])
            torch.testing.assert_close(y[j, :tokens], cropped[0])
        metrics = m.describe(h, x, n)
        self.assertEqual(metrics["mass_gt_2p58s"], 0.)
        self.assertGreater(metrics["entropy_nats"], 0.)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA for native varlen FlashAttention")
    def test_cuda_bf16_windows(self):
        for radius in (271, 1371):
            t = radius + 63
            valid = torch.arange(t, device="cuda")[None, :] < torch.tensor([t-4, 117], device="cuda")[:, None]
            inputs = tuple(torch.randn(2, t, 4, 24, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                           for _ in range(3))
            upstream = torch.randn_like(inputs[0])
            ref = project(dense, tuple(x.float() for x in inputs), valid, radius, upstream.float())
            actual = project(_flash, inputs, valid, radius, upstream)
            errors = []
            for value, expected in zip(actual, ref, strict=True):
                self.assertFalse(value[~valid].count_nonzero())
                relative = (value.float()-expected).norm()/expected.norm()
                errors.append(relative.item())
                self.assertLess(relative.item(), .025, errors)
            print("FlashAttention radius", radius, "relative errors [out,dq,dk,dv]", errors, flush=True)
        m = self.model.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(self.h.cuda().bfloat16(), self.x.cuda(), self.lengths.cuda())
            loss = y.float().square().mean()
        loss.backward()
        torch.testing.assert_close(y.cpu(), (self.h*self.valid[..., None]).bfloat16(), atol=0, rtol=0)
        self.assertTrue(m.out.weight.grad.count_nonzero())


if __name__ == "__main__":
    unittest.main()
