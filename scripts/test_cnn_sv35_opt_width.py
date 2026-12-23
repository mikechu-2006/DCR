"""Geometry, packed windows, and actual replay-aware budget matching."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import cnn_sv35_opt_width as width

STATS = {"mean": [0.0] * 20, "std": [1.0] * 20}


class WidthTests(unittest.TestCase):
    def test_reference_and_stem(self):
        state = torch.random.get_rng_state()
        ref = width.base.NoSV("H60", 1, STATS)
        std = width.make("H60", 1, STATS, 96)
        wide = width.make("H60", 1, STATS, 128)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        digest = width.base.rf.old.state_digest
        self.assertEqual(digest(ref), digest(std))
        self.assertEqual(digest(ref.local.conv1), digest(wide.local.conv1))
        self.assertEqual(digest(ref.local.conv2), digest(wide.local.conv2))
        self.assertEqual(wide.field, 6001)
        self.assertEqual(wide.attention.ffn[1].out_features, 256)
        self.assertEqual(wide.attention.freq.numel(), 16)
        self.assertEqual(len(wide.local.blocks), 12)
        self.assertEqual(width._arch(128)["params"], 991938)
        for key, value in width._arch(96).items():
            self.assertEqual(value, width.cost.architecture()[key])

    def test_wide_insertion_and_masking(self):
        warm = width.make("S", 2, STATS, 128)
        joint = width.make("H60", 2, STATS, 128)
        x = torch.randn(2, 20, 60)
        lengths = torch.tensor([59, 43])
        od = torch.tensor([1.0, -1.0])
        p = torch.zeros(2, 30)
        p[:, 1:19] = 1.0
        torch.testing.assert_close(
            warm(x, od, p, lengths), joint(x, od, p, lengths), rtol=0, atol=0
        )
        with torch.no_grad():
            joint.od_slope.fill_(0.25)
            torch.nn.init.normal_(joint.attention.out.weight, std=0.05)
        value = joint(x, od, p, lengths)
        with torch.no_grad():
            x[:, 12:] = 1000.0
            x[1, :, 43:] = 1000.0
            torch.testing.assert_close(value, joint(x, -od, p, lengths) + 0.5 * od)
        joint(x, od, p, lengths).sum().backward()
        self.assertGreater(joint.attention.qkv.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(
            joint.local.conv1.weight.grad[:, 12:].count_nonzero().item(), 0
        )

    def test_width_agnostic_attention_matches_original_with_nonzero_branches(self):
        old = width.make("H60", 2, STATS, 96).attention
        new = width._HiddenAttention(96, old.radius, STATS)
        torch.nn.init.normal_(old.out.weight, std=0.05)
        torch.nn.init.normal_(old.ffn[-1].weight, std=0.05)
        new.load_state_dict(old.state_dict())
        h = torch.randn(2, 29, 96)
        x = torch.randn(2, 20, 58)
        lengths = torch.tensor([57, 45])
        torch.testing.assert_close(
            new(h, x, lengths), old(h, x, lengths), rtol=0, atol=0
        )

    def test_packed_scatter_and_backward(self):
        for d in (24, 32):
            valid = torch.tensor([[True, True, False], [True, True, True]])
            q = torch.randn(2, 3, 4, d, requires_grad=True)

            def mock_flash(qq, k, v, cu, t, r):
                self.assertEqual((t, r), (3, 1371))
                self.assertEqual(cu.tolist(), [0, 2, 5])
                torch.testing.assert_close(qq, q[valid])
                return qq

            with patch.object(width.attention._FlashWindow, "apply", mock_flash):
                out = width._packed(q, q, q, valid, 1371)
            torch.testing.assert_close(out, q * valid[..., None, None])
            out.sum().backward()
            torch.testing.assert_close(
                q.grad, valid[..., None, None].expand_as(q).float()
            )

    def test_phase_prefixes_include_replay_and_padding(self):
        frames = {0: 400001, 1: 40015, 2: 400015}
        schedule = [([0, 1, 2], np.arange(i + 1)) for i in range(61)]
        config = dict(
            seed=0,
            schedule_sha256=width.base.train.plan_digest(schedule),
            max_frames=width.cost.MAX_FRAMES,
        )
        ctx = (SimpleNamespace(frames=frames), None, None, schedule, STATS, config)
        with patch.object(
            width.base, "schedules", return_value=(((24, 300), (61, 1891)),)
        ):
            s, j, ref = width.plans(ctx, 96)
            w, h, wide = width.plans(ctx, 128)
        json.dumps(wide, allow_nan=False)
        self.assertEqual(ref["ratio"], 1.0)
        self.assertEqual(wide["target_flops"], ref["flops"])
        self.assertEqual((len(s), len(j)), (24, 37))
        self.assertIs(w[0], s[0])
        self.assertIs(h[0], j[0])
        for stage in ("warm", "joint"):
            info = wide[stage]
            self.assertLessEqual(info["delta_flops"], 0)
            self.assertGreater(info["delta_flops"] + info["next_step_flops"], 0)
            self.assertEqual(info["replay_steps"], info["steps"])
            self.assertEqual(
                info["padded_tokens"], info["steps"] * (200010 + 20010 + 200010)
            )
            self.assertEqual(
                info["backward_qk_flops"], 2 * 128 * info["position_pairs"]
            )
            self.assertGreater(info["replay_flops"], 0)
        self.assertEqual(wide["warm"]["position_pairs"], 0)
        self.assertGreater(wide["joint"]["position_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
