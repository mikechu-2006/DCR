"""CPU checks for the P4 channel ablations and the two OD injection paths."""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402
from dcr.cnn_input import ARMS, InputCNN  # noqa: E402


# Independent zero-based expectations for the original 20 raster channels.
DROP = {
    "full": (), "no_scroll": (17, 18), "no_kiai": (19,), "no_scroll_kiai": (17, 18, 19),
    "no_sv": (17,), "no_sv_change": (18,), "od_head": (), "od_input": (), "od_both": (),
}
INPUT = {"od_input", "od_both"}
HEAD = {"od_head", "od_both"}
OD_CONTROLS = ("full", "od_head", "od_input", "od_both")


class InputCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))

    def setUp(self):
        self.lengths = torch.tensor([1, 99, 180])
        self.od = torch.tensor([-1., .5, 1.5])
        g = torch.Generator().manual_seed(45)
        self.x = torch.randn(3, 20, 180, generator=g)
        self.valid = torch.arange(180) < self.lengths[:, None]
        self.p = self.valid[:, ::2].float()

    @torch.no_grad()
    def test_shared_weights_and_od_identity(self):
        for seed in (0, 2):
            original = CNNHistory("A", seed)
            scores = original(self.x, None, self.p, self.lengths)
            for arm in OD_CONTROLS:
                with self.subTest(seed=seed, arm=arm):
                    model = InputCNN(arm, seed=seed)
                    weights = dict(model.local.named_parameters())
                    for name, expected in original.local.named_parameters():
                        actual = weights[name]
                        if name == "conv1.weight":
                            self.assertEqual(actual.size(1), 21)
                            self.assertEqual(torch.count_nonzero(actual[:, 20]).item(), 0)
                            actual = actual[:, :20]
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(model.od_slope.item(), 0.)
                    actual = model(self.x, self.od, self.p, self.lengths)
                    torch.testing.assert_close(actual, scores, rtol=1e-5, atol=1e-5)

    @torch.no_grad()
    def test_exact_input_to_first_convolution(self):
        self.assertEqual(tuple(ARMS), tuple(DROP))
        original = self.x.clone()
        for arm, dropped in DROP.items():
            with self.subTest(arm=arm):
                model = InputCNN(arm)
                captured = []
                hook = model.local.conv1.register_forward_pre_hook(
                    lambda _, inputs: captured.append(inputs[0].detach().clone()))
                try:
                    model(self.x, self.od, self.p, self.lengths)
                finally:
                    hook.remove()
                self.assertEqual(len(captured), 1)
                expected = original * self.valid[:, None, :]
                expected[:, list(dropped)] = 0
                od = self.od if arm in INPUT else torch.zeros_like(self.od)
                extra = od[:, None] * self.valid
                want = torch.cat([expected, extra[:, None, :]], dim=1)
                torch.testing.assert_close(captured[0], want, rtol=0, atol=0)
                torch.testing.assert_close(self.x, original, rtol=0, atol=0)

    def test_initial_gradients_reach_enabled_channels_and_od_paths_only(self):
        for arm, dropped in DROP.items():
            with self.subTest(arm=arm):
                model = InputCNN(arm)
                scores = model(self.x, self.od, self.p, self.lengths)
                (scores[2] - scores[0]).backward()
                grad = model.local.conv1.weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                inactive = (grad[:, :20].abs().sum(dim=(0, 2)) == 0).nonzero().flatten().tolist()
                self.assertEqual(inactive, list(dropped))
                self.assertEqual(grad[:, 20].norm().item() > 0., arm in INPUT)
                slope_grad = model.od_slope.grad
                if arm in HEAD:
                    self.assertAlmostEqual(slope_grad.item(), (self.od[2]-self.od[0]).item(), places=5)
                elif slope_grad is not None:
                    self.assertEqual(slope_grad.item(), 0.)

    @torch.no_grad()
    def test_od_score_shift_and_nonconstant_local_response(self):
        outputs = {}
        for arm in OD_CONTROLS:
            model = InputCNN(arm, seed=4)
            if arm in HEAD:
                model.od_slope.fill_(.375)
            if arm in INPUT:
                model.local.conv1.weight[:, 20, 2] = torch.linspace(-.3, .3, 64)
            result, info = model(self.x, self.od, self.p, self.lengths, return_details=True)
            shift = .375*self.od if arm in HEAD else torch.zeros_like(self.od)
            torch.testing.assert_close(info["shift"], shift)
            torch.testing.assert_close(result, square_threshold(info["r"], self.p)[0] + shift)
            torch.testing.assert_close(result, square_threshold(info["r"] + shift[:, None], self.p)[0])
            # OD acts on real frames only, even when padded values are arbitrary.
            extended = F.pad(self.x, (0, 80), value=47.)
            padded = model(extended, self.od, F.pad(self.p, (0, 40)), self.lengths)
            torch.testing.assert_close(padded, result, rtol=1e-5, atol=1e-5)
            outputs[arm] = info["r"]
        torch.testing.assert_close(outputs["od_head"], outputs["full"])
        torch.testing.assert_close(outputs["od_both"], outputs["od_input"])
        self.assertGreater((outputs["od_input"][-1] - outputs["full"][-1]).std().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
