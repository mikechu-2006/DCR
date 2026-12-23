"""Check single-pass reflection symmetry, gradients and warm-start compatibility."""
import io
import unittest

import torch

from dcr.cnn_history_train import optimizer_for
from dcr.cnn_sv35_c2 import C2NoSV, tie_module
from dcr.cnn_sv35_mirror import mirror_lanes
from scripts.cnn_sv35_train import NoSV


class C2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.stats = dict(mean=[0.] * 20, std=[1.] * 20)
        self.x = torch.randn((2, 20, 120), generator=torch.Generator().manual_seed(11))
        p = torch.ones((2, 60))
        p[0, 44:] = 0.
        self.args = torch.tensor([-.6, .4]), p, torch.tensor([87, 120])

    def active(self, arm):
        net = C2NoSV(arm, 2, self.stats)
        with torch.no_grad():
            net.od_slope.fill_(.4)
            if net.attention is not None:
                # Allow QKV gradients and exercise RoPE through both residuals.
                rng = torch.Generator().manual_seed(9)
                net.attention.out.tied.weight.normal_(std=.04, generator=rng)
                net.attention.ffn[-1].tied.weight.normal_(std=.04, generator=rng)
        return net

    def test_parameter_counts_initialization_and_optimizer(self):
        for arm, size in (("M", 251746), ("S", 251746), ("H60", 289138)):
            net = C2NoSV(arm, 1, self.stats)
            base = NoSV(arm, 1, self.stats)
            self.assertEqual(sum(p.numel() for p in net.parameters()), size)
            for name, p in net.named_parameters():
                key = name.replace(".tied.", ".")
                w = base.get_parameter(key)
                if key.startswith("attention.qkv."):
                    expected = w.unflatten(0, (3, 96))[:, :48].flatten(0, 1)
                elif key == "local.head.weight":
                    expected = w[:, :48]
                elif key in ("local.head.bias", "od_slope"):
                    expected = w
                else:
                    expected = w[:len(w) // 2]
                self.assertTrue(torch.equal(p, expected), name)
                self.assertEqual(p.untyped_storage().nbytes(), p.numel() * p.element_size())
            for stage in ("warm", "joint"):
                def options(model):
                    settings = {id(p): (g["lr"], g["weight_decay"])
                                for g in optimizer_for(model, stage).param_groups for p in g["params"]}
                    return {k.replace(".tied.", "."): settings[id(p)] for k, p in model.named_parameters()}
                self.assertEqual(options(net), options(base))

    def test_attention_head_pairing(self):
        net = self.active("H60")
        qkv = net.attention.qkv
        x = torch.randn(2, 16, 96, generator=torch.Generator().manual_seed(4))
        out = qkv(x).unflatten(-1, (3, 4, 24))
        flipped = qkv(x.roll(48, -1)).unflatten(-1, (3, 4, 24))
        torch.testing.assert_close(flipped, out.roll(2, -2), rtol=1e-5, atol=2e-6)

    @torch.no_grad()
    def test_forward_and_local_not_global_reflection(self):
        for arm in ("M", "S", "H60"):
            model = self.active(arm)
            y = self.x.clone()
            y[:1] = mirror_lanes(y[:1])
            y[:, 12:] = -100.
            y[0, :, 87:] = 100.
            s, d = model(self.x, *self.args, return_details=True)
            t, e = model(y, *self.args, return_details=True)
            torch.testing.assert_close(t, s, rtol=0., atol=1e-5)
            torch.testing.assert_close(e["r"], d["r"], rtol=0., atol=1e-5)
            self.assertFalse(e["r"][0, 44:].count_nonzero())
            y[0, :, 48:87] = self.x[0, :, 48:87]
            _, partial = model(y, *self.args, return_details=True)
            # A hand switch within a pattern is distinguishable from a global swap.
            self.assertGreater((d["r"] - partial["r"]).abs().max().item(), .001)

    def test_reflected_gradients(self):
        for arm in ("M", "H60"):
            model = self.active(arm).double()
            x = self.x.double().requires_grad_()
            y = mirror_lanes(x.detach()).requires_grad_()
            scores = model(x, *self.args)
            reflected = model(y, *self.args)
            a = torch.autograd.grad(scores.sum(), [x, *model.parameters()])
            b = torch.autograd.grad(reflected.sum(), [y, *model.parameters()])
            torch.testing.assert_close(a[0], mirror_lanes(b[0]), rtol=0., atol=1e-10)
            self.assertFalse(a[0][:, 12:].count_nonzero())
            for (name, _), u, v in zip(model.named_parameters(), a[1:], b[1:], strict=True):
                torch.testing.assert_close(u, v, rtol=0., atol=1e-10, msg=name)
                if name == "attention.qkv.tied.weight":
                    self.assertTrue(u.count_nonzero())

    def test_bf16_autocast_and_training_step(self):
        for arm in ("M", "H60"):
            model = self.active(arm)
            opt = optimizer_for(model, "joint")
            with torch.autocast("cpu", dtype=torch.bfloat16):
                a, d = model(self.x, *self.args, return_details=True)
                b, e = model(mirror_lanes(self.x), *self.args, return_details=True)
            # Dense reductions can round differently after exchanging channels.
            torch.testing.assert_close(a, b, rtol=.02, atol=.02)
            torch.testing.assert_close(d["r"], e["r"], rtol=.05, atol=.05)
            a.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            opt.step()
            self.assertFalse(model.local.conv1.weight[:, 12:].count_nonzero())
            w = model.local.blocks[4].temporal.weight
            self.assertTrue(torch.equal(w[:48], w[48:].roll(48, 1)))

    @torch.no_grad()
    def test_warm_and_checkpoint_round_trip(self):
        warm = self.active("S")
        warm.local.conv1.tied.weight.mul_(.45)
        inserted = C2NoSV("H60", 2, self.stats)
        inserted.local.load_state_dict(warm.local.state_dict())
        inserted.od_slope.copy_(warm.od_slope)
        self.assertTrue(torch.equal(warm(self.x, *self.args), inserted(self.x, *self.args)))
        buf = io.BytesIO()
        net = self.active("H60")
        torch.save(net.state_dict(), buf)
        buf.seek(0)
        inserted.load_state_dict(torch.load(buf, weights_only=True))
        self.assertTrue(torch.equal(net(self.x, *self.args), inserted(self.x, *self.args)))

    def test_reject_duplicate_tying_or_raw_path(self):
        with self.assertRaises(ValueError):
            tie_module(self.active("M"))
        with self.assertRaises(ValueError):
            C2NoSV("R60", 0, self.stats)


if __name__ == "__main__":
    unittest.main()
