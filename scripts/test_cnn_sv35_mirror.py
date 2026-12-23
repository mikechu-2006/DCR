"""Symmetry, warm insertion and paired-gradient tests for H60."""
import unittest

import torch

from dcr.cnn_history import square_threshold
from dcr.cnn_rf import SCALE
from dcr.cnn_sv35_mirror import MirrorNoSV, mirror_lanes
from scripts.cnn_sv35_train import NoSV


class MirrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.Generator().manual_seed(3)
        self.stats = dict(mean=[0.] * 20, std=[1.] * 20)
        self.x = torch.randn((2, 20, 80), generator=rng)
        self.od = torch.tensor([-.4, 1.7])
        self.lengths = torch.tensor([61, 80])
        self.p = torch.zeros((2, 40))
        self.p[0, [0, 5, 30]] = torch.tensor([.4, .6, 2.])
        self.p[1, [3, 6, 25, 39]] = torch.tensor([1., 2., 1., 2.])
        self.args = self.od, self.p, self.lengths

    def model(self):
        net = MirrorNoSV("H60", 1, self.stats)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            # Activate both attention residuals. OD must stay out of the stem
            # even if the checkpoint's suppressed filters were nonzero.
            net.attention.out.weight.normal_(std=.1)
            net.attention.ffn[-1].weight.normal_(std=.1)
            net.local.conv1.weight[:, 12:].fill_(.5)
            net.od_slope.fill_(.23)
        return net

    def test_reflect_groups_without_reversing_time(self):
        order = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, *range(12, 20)]
        y = mirror_lanes(self.x)
        self.assertTrue(torch.equal(y, self.x[:, order]))
        self.assertTrue(torch.equal(mirror_lanes(y), self.x))
        self.assertTrue(torch.equal(mirror_lanes(y[:, :12]), self.x[:, :12]))

    @torch.no_grad()
    def test_identical_initialization_and_warm_insertion(self):
        warm = MirrorNoSV("S", 3, self.stats)
        joint = MirrorNoSV("H60", 3, self.stats)
        for net in (warm, joint):
            ref = NoSV(net.arm, 3, self.stats)
            self.assertEqual(net.state_dict().keys(), ref.state_dict().keys())
            for key, value in net.state_dict().items():
                self.assertTrue(torch.equal(value, ref.state_dict()[key]), key)
        warm.local.conv2.weight.mul_(1.3)
        warm.od_slope.fill_(.1)
        joint.local.load_state_dict(warm.local.state_dict())
        joint.od_slope.copy_(warm.od_slope)
        self.assertTrue(torch.equal(warm(self.x, *self.args), joint(self.x, *self.args)))

    @torch.no_grad()
    def test_mirror_one_chart_and_ignore_padding_and_metadata(self):
        model = self.model()
        y = self.x.clone()
        y[:1] = mirror_lanes(y[:1])
        y[0, :, 61:] = 123.
        y[:, 12:] = -45.
        for training in (True, False):
            model.train(training)
            a, info = model(self.x, *self.args, return_details=True)
            b, other = model(y, *self.args, return_details=True)
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a, model(y[:, :12], *self.args)))
            for key in ("r", "w", "shift"):
                self.assertTrue(torch.equal(info[key], other[key]))
            self.assertFalse(info["r"][0, 31:].count_nonzero())
            self.assertFalse(info["w"][0, 31:].count_nonzero())
            self.assertTrue(torch.equal(info["shift"], self.od * .23))

    def test_mean_before_pool_matches_two_pass_reference_and_gradients(self):
        model = self.model().double()
        ref = NoSV("H60", 1, self.stats).double()
        ref.load_state_dict(model.state_dict())
        x = self.x.double().requires_grad_()
        y = x.detach().clone().requires_grad_()
        scores, details = model(x, *self.args, return_details=True)
        u, v = [ref(z, *self.args, return_details=True) for z in (y, mirror_lanes(y))]
        r = (u[1]["r"] + v[1]["r"]) / 2
        d, w = square_threshold(r, self.p, delta=SCALE**2)
        expected = d + ref.od_slope * self.od.double()
        self.assertGreater((scores - (u[0] + v[0]) / 2).abs().max().item(), 1e-5)
        torch.testing.assert_close(scores, expected)
        torch.testing.assert_close(details["r"], r)
        torch.testing.assert_close(details["w"], w)
        scores.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, y.grad)
        self.assertFalse(x.grad[:, 12:].count_nonzero())
        self.assertFalse(x.grad[0, :, 61:].count_nonzero())
        self.assertTrue(model.attention.qkv.weight.grad.count_nonzero())
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.grad, ref.get_parameter(name).grad, msg=name)

    def test_reject_wrong_geometry_or_raw_bypass(self):
        with self.assertRaises(ValueError):
            MirrorNoSV("R60", 0, self.stats)
        model = self.model()
        for x in (self.x[:, :11], self.x[:, :, :79]):
            with self.assertRaises(ValueError):
                model(x, *self.args)
        with self.assertRaises(ValueError):
            model(self.x, *self.args, local_features=())


if __name__ == "__main__":
    unittest.main()
