"""Regression tests for OD, bypass masking and paired initialization."""
import unittest

import torch

from scripts.cnn_sv35_train import ARMS, NoSV, rf, schedules


class RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.stats = dict(mean=[0.] * 20, std=[1.] * 20)
        self.args = (torch.tensor([-.5, 1.]), torch.ones(2, 40), torch.tensor([80, 80]))

    def test_both_paths_ignore_sv_even_with_active_attention(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = NoSV(arm, 0, self.stats)
                # Avoid a false pass from a zero-initialized weight path.
                with torch.no_grad():
                    model.local.conv1.weight[:, 12:14].normal_(std=.1)
                    if model.attention is not None:
                        model.attention.out.weight.normal_(std=.1)
                x = torch.randn(2, 20, 80, requires_grad=True)
                d = model(x, *self.args)
                y = x.detach().clone()
                y[:, 17:19] = torch.randn_like(y[:, 17:19]) * 10
                self.assertTrue(torch.equal(d, model(y, *self.args)))
                d.sum().backward()
                self.assertFalse(x.grad[:, 17:19].count_nonzero())
                self.assertTrue(x.grad[:, :12].count_nonzero())
                self.assertEqual(bool(x.grad[:, 12:17].count_nonzero()), arm == "R60")
                self.assertFalse(model.local.conv1.weight.grad[:, 12:].count_nonzero())

    @torch.no_grad()
    def test_readout_only(self):
        x = torch.randn(2, 20, 80)
        for arm in ARMS:
            model = NoSV(arm, 1, self.stats)
            model.od_slope.fill_(.2)
            model.local.conv1.weight[:, 14].fill_(.5)
            z, p, n = self.args
            score, info = model(x, z, p, n, return_details=True)
            base, other = model(x, z*0, p, n, return_details=True)
            self.assertTrue(torch.equal(info["r"], other["r"]))
            torch.testing.assert_close(score, base + z*.2)

    @torch.no_grad()
    def test_matching_insertion_and_fields(self):
        fields = dict(S=517, M=1601, L=6001, XL=12001, H60=6001, R60=6001)
        x = torch.randn(2, 20, 80)
        for seed in range(3):
            warm = NoSV("S", seed, self.stats)
            for arm in ARMS:
                model = NoSV(arm, seed, self.stats)
                self.assertEqual(model.field, fields[arm])
                self.assertEqual(rf.old.state_digest(model.local), rf.old.state_digest(warm.local))
                if arm in ("H60", "R60"):
                    self.assertTrue(torch.equal(model(x, *self.args), warm(x, *self.args)))

    def test_schedules(self):
        self.assertEqual(schedules(), (((1772, 100033), (5326, 300016)),
                                       ((1767, 100038), (5314, 300023)),
                                       ((1774, 100001), (5318, 300037))))


if __name__ == "__main__":
    unittest.main()
