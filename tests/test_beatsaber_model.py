"""Beat Saber H60 geometry, padding, pooling and training-stage checks."""

import unittest

import torch

from dcr.beatsaber_model import BeatSaberH60


class BeatSaberModelTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(8)
            self.net = BeatSaberH60()
            self.x = torch.randn(2, 128, 600)
        self.lengths = torch.tensor([138, 600])
        self.mass = torch.zeros(2, 300)
        self.mass[0, [0, 24, 68]] = torch.tensor([1.0, 3.0, 1.0])
        self.mass[1, [37, 65, 299]] = 1

    @torch.no_grad()
    def test_padded_batch_matches_independent_chart(self):
        # Make the initially identity attention and zero u head nontrivial.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(5)
            self.net.attention.out.reset_parameters()
            self.net.attention.ffn[-1].reset_parameters()
            self.net.u_head.reset_parameters()
        self.x[0, :, 138:] = float("nan")
        d, u, aux = self.net(self.x, self.mass, self.lengths, return_details=True)
        d0, u0, aux0 = self.net(
            self.x[:1, :, :138],
            self.mass[:1, :69],
            self.lengths[:1],
            return_details=True,
        )
        torch.testing.assert_close(d[:1], d0)
        torch.testing.assert_close(u[:1], u0)
        self.assertTrue((u.abs() <= 0.7).all())
        for key in ("r", "w"):
            torch.testing.assert_close(aux[key][:1, :69], aux0[key])
            self.assertEqual(aux[key][0, 69:].count_nonzero(), 0)

    def test_threshold_and_gradients(self):
        d, u, aux = self.net(self.x, self.mass, self.lengths, return_details=True)
        torch.testing.assert_close(u, torch.zeros_like(u))
        residual = (aux["r"] - d[:, None]).relu()
        loss = (self.mass * residual.square()).sum(1) / self.mass.sum(1)
        torch.testing.assert_close(loss, torch.full_like(d, 0.4**2))
        aux["r"].retain_grad()
        (d.sum() + u.sum()).backward()
        torch.testing.assert_close(aux["r"].grad, aux["w"])
        for layer in (self.net.conv1, self.net.attention.out, self.net.u_head):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum(), 0)

    def test_d_only_stage(self):
        d, u = self.net(self.x, self.mass, self.lengths, use_u=False)
        self.assertFalse(u.requires_grad)
        self.assertEqual(u.count_nonzero(), 0)
        d.sum().backward()
        self.assertIsNone(self.net.u_head.weight.grad)

    def test_invalid_geometry_and_mass(self):
        with self.assertRaises(ValueError):
            self.net(self.x, self.mass, torch.tensor([137, 600]))
        with self.assertRaises(ValueError):
            self.net(self.x, self.mass[:, :-1], self.lengths)
        with self.assertRaises(ValueError):
            self.net(self.x, torch.zeros_like(self.mass), self.lengths)
        self.mass[0, 69] = 1
        with self.assertRaises(ValueError):
            self.net(self.x, self.mass, self.lengths)


if __name__ == "__main__":
    unittest.main()
