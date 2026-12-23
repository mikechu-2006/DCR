"""Run CPU regression and mechanism checks with python scripts/test_cnn_history_model.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import CNNHistory, exponential_states, square_threshold  # noqa: E402


def check(a, b, atol=1e-5, rtol=1e-4):
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def batch():
    # Deliberately use nonzero input padding to test masks, including a
    # one-frame chart and an odd final token in a partial 200 ms bucket.
    lengths = torch.tensor([1, 99, 180])
    x, hist = torch.randn(3, 20, 180), torch.randn(3, 12, 180)
    p = (torch.arange(90) * 2 < lengths[:, None]).float()
    return x, hist, p, lengths


class TestCNNHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(314159)

    def test_threshold_known_answers_and_dilution(self):
        r = torch.tensor([[2., 3., 6., 8.]], requires_grad=True)
        p = torch.ones_like(r)
        score, w = square_threshold(r, p, 2.5)
        check(score, torch.tensor([5.]))
        check(w, torch.tensor([[0., 0., 0.25, 0.75]]))
        check(torch.autograd.grad(score.sum(), r)[0], w)
        p = torch.tensor([[0., 1., 3., 4.]])
        flat, w = square_threshold(torch.full_like(p, 0.75), p)
        check(flat, torch.tensor([0.65]))
        check(w, p / p.sum())
        peak, w = square_threshold(r, p)
        check(peak, torch.tensor([8 - (0.08 / 4) ** 0.5]))
        check(w, torch.tensor([[0., 0., 0., 1.]]))
        p[0, 0] = 1
        self.assertLess(square_threshold(r, p)[0].item(), peak.item())
        for invalid in (p * 0, -p, p * float("nan")):
            with self.assertRaises(ValueError):
                square_threshold(r, invalid)
        with self.assertRaises(ValueError):
            square_threshold(r * float("inf"), p)

    def test_threshold_gradcheck_and_fp32_accuracy(self):
        r = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)
        p = torch.randint(0, 5, r.shape)
        p[:, 0] = 2
        self.assertTrue(torch.autograd.gradcheck(lambda z: square_threshold(z, p)[0], (r,)))
        # One point is exactly on the threshold, one point is active.
        k = torch.tensor([[0., 1., 3.]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: square_threshold(z, torch.ones_like(z), 4 / 3)[0], (k,)))
        r = torch.randn(8, 1137)
        p = torch.randint(0, 7, r.shape)
        score, w = square_threshold(r, p)
        residual = (p * (r - score[:, None]).relu().square()).sum(1) / p.sum(1) - 0.01
        self.assertLess(residual.abs().max().item(), 1e-5)
        check(w.sum(1), torch.ones(8))
        self.assertTrue((w[r <= score[:, None]] == 0).all())

    def test_matched_initialization_and_branch_gradients(self):
        data = batch()
        state = torch.random.get_rng_state()
        models = [CNNHistory(arm, seed=5) for arm in "ABCDE"]
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        common = {key: val.clone() for key, val in models[1].history.state_dict().items()}
        scores = []
        for model, count in zip(models, (505089, 517313, 541889, 525633, 525633)):
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            score, detail = model(*data, return_details=True)
            scores.append(score.detach())
            self.assertTrue(torch.equal(scores[0], scores[-1]))
            self.assertEqual(detail["h"].shape, (3, 90, 96))
            self.assertEqual(detail["m"].shape, (3, 9, 4))
            self.assertFalse(detail["s"].count_nonzero())
            if model.arm == "A":
                continue
            for key, tensor in model.history.state_dict().items():
                if key in common:
                    self.assertTrue(torch.equal(tensor, common[key]))
            score.sum().backward()
            branch = model.history
            self.assertGreater(branch.gate.weight.grad.norm().item(), 0)
            self.assertEqual(branch.encoder.conv1.weight.grad.norm().item(), 0)
            with torch.no_grad():
                branch.gate.weight.sub_(branch.gate.weight.grad * 0.05)
            model.zero_grad(set_to_none=True)
            model(*data).sum().backward()
            for name, param in branch.named_parameters():
                self.assertGreater(param.grad.norm().item(), 0, (model.arm, name))
        for a, b in zip(models[3].history.attention.parameters(), models[4].history.attention.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_local_receptive_field_and_halo_chunks(self):
        local = CNNHistory("A").local
        x = torch.randn(1, 20, 840, requires_grad=True)
        h, d = local(x, torch.tensor([840]))
        grad = torch.autograd.grad(d[0, 210], x)[0].abs().sum((0, 1))
        nonzero = torch.nonzero(grad).flatten()
        self.assertEqual((nonzero[0].item(), nonzero[-1].item()), (420 - 258, 420 + 258))
        # The two extracted cores meet at frame 420 with 258 real halo frames.
        left, ld = local(x[:, :, :678], torch.tensor([678]))
        right, rd = local(x[:, :, 162:], torch.tensor([678]))
        check(h, torch.cat((left[:, :210], right[:, 129:]), dim=1))
        check(d, torch.cat((ld[:, :210], rd[:, 129:]), dim=1))

    def test_padding_cache_and_causal_history(self):
        x, hist, p, lengths = batch()
        for arm in "ABCDE":
            model = CNNHistory(arm, query_chunk=3)
            with torch.no_grad():
                for block in model.local.blocks:
                    block.norm.bias.fill_(0.2)
                if model.history is not None:
                    model.history.gate.weight.normal_()
                score, detail = model(x, hist, p, lengths, return_details=True)
                cached = (detail["h"], detail["d"])
                check(model(None, hist, p, lengths, local_features=cached), score)
                for row, frames in enumerate([20, 100, 180]):
                    sl = slice(row, row + 1)
                    other = model(x[sl, :, :frames], hist[sl, :, :frames],
                                  p[sl, :frames // 2], lengths[sl])
                    check(other, score[sl])
                self.assertFalse(detail["m"][0].count_nonzero())
                self.assertFalse(detail["m"][1, 5:].count_nonzero())
                self.assertFalse(detail["d"][1, 50:].count_nonzero())
                if arm == "A":
                    continue
                altered = hist.clone()
                altered[:, :, 80:] = torch.randn_like(altered[:, :, 80:])
                m = model.history.memory(altered, lengths)
                check(m[:, :5], detail["m"][:, :5], atol=0, rtol=0)
                self.assertFalse(torch.equal(m[2, 5:], detail["m"][2, 5:]))
                self.assertFalse(model.history.memory(hist * 0, lengths).count_nonzero())

    def test_history_cnn_44_frames_and_lane_isolation(self):
        encoder = CNNHistory("B").history.encoder
        hist = torch.randn(1, 12, 100, requires_grad=True)
        z = encoder(hist, torch.tensor([100]))
        grad = torch.autograd.grad(z[0, 3, :16].sum(), hist)[0]
        self.assertFalse(grad[:, 3:].count_nonzero())
        idx = grad.abs().sum((0, 1)).nonzero().flatten()
        self.assertEqual((idx[0].item(), idx[-1].item()), (36, 79))
        with torch.no_grad():
            hist[:, :3, 60:80] = 0
            z = encoder(hist, torch.tensor([100]))
            self.assertFalse(z[0, 3, :16].count_nonzero())
            self.assertTrue(z[0, 3, 16:].count_nonzero())

    def test_parallel_ema_reference_and_long_silence(self):
        history = CNNHistory("B").history
        u = torch.randn(2, 333, 64, requires_grad=True)
        rho = history.log_decay.exp()
        state = torch.zeros_like(u[:, 0])
        states = []
        for step in u.unbind(1):
            state = rho * state + (1 - rho) * step
            states.append(state)
        serial = torch.stack(states, dim=1)
        parallel = exponential_states(u, history.log_decay)
        check(parallel, serial)
        check(torch.autograd.grad(parallel.sum(), u)[0], torch.autograd.grad(serial.sum(), u)[0])
        long_u = torch.zeros(1, 20289, 64)
        long_u[:, 0] = 1
        long_h = exponential_states(long_u, history.log_decay)
        self.assertTrue(torch.isfinite(long_h).all())
        self.assertTrue((long_h[:, -1].abs() < 1e-24).all())

    def test_attention_chunked_forward_and_backward(self):
        for arm in "DE":
            dense = CNNHistory(arm, query_chunk=256)
            chunks = CNNHistory(arm, query_chunk=3)
            x, hist, p, lengths = batch()
            with torch.no_grad():
                dense.history.gate.weight.normal_(std=0.2)
                chunks.load_state_dict(dense.state_dict())
            outputs = []
            for model in (dense, chunks):
                score, detail = model(x, hist, p, lengths, return_details=True)
                score.sum().backward()
                outputs += [score, detail["m"]]
            check(outputs[0], outputs[2])
            check(outputs[1], outputs[3])
            for a, b in zip(dense.parameters(), chunks.parameters()):
                check(a.grad, b.grad)

    def test_attention_scalar_values_and_silence(self):
        u = torch.zeros(1, 100, 64)
        values = torch.ones(1, 100, 4)
        for arm in "DE":
            attn = CNNHistory(arm, query_chunk=13).history.attention
            with torch.no_grad():
                memory = attn(u, values)
                with_rest = attn(u, F.pad(values[:, 50:], (0, 0, 50, 0)))
            if arm == "D":
                check(memory, values)
            else:
                lags = torch.arange(1, 101).double()
                bins = (lags.log2() * 2).floor()
                expected = (0.2 / (2 + 0.2 * 2 ** (bins / 2))).cumsum(0)
                check(memory[0, :, 0], expected.float())
                self.assertGreater(memory[0, 99, 0], memory[0, 9, 0])
            self.assertFalse(with_rest[:, :50].count_nonzero())
            self.assertTrue((with_rest[:, -1] < memory[:, -1]).all())

    def test_microbatch_score_gradient_replay(self):
        model = CNNHistory("D", query_chunk=3)
        with torch.no_grad():
            model.history.gate.weight.normal_(std=0.1)
        data = batch()
        first, second = torch.tensor([0, 0, 1]), torch.tensor([1, 2, 2])
        targets = torch.tensor([1., 0., 0.5])

        def loss(scores):
            return F.binary_cross_entropy_with_logits(scores[second] - scores[first], targets)

        score = model(*data)
        loss(score).backward()
        direct = [t.grad.detach().clone() for t in model.parameters()]
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            scores = model(*data)
        scores.requires_grad_(True)
        coeff = torch.autograd.grad(loss(scores), scores)[0]
        for part in (slice(0, 2), slice(2, 3)):
            model(*(t[part] for t in data)).backward(coeff[part])
        for expected, t in zip(direct, model.parameters()):
            check(t.grad, expected)

    def test_bf16_autocast(self):
        x, hist, p, lengths = batch()
        for arm in "ABCDE":
            model = CNNHistory(arm, query_chunk=3)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                score, detail = model(x.bfloat16(), hist.bfloat16(), p, lengths, return_details=True)
            score.sum().backward()
            self.assertEqual(score.dtype, torch.float32)
            self.assertEqual(detail["m"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(model.local.conv1.weight.grad).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
