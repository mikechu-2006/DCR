import json

import numpy as np
import pytest
import torch

from scripts import cnn_sv35_backbone_train as bb, cnn_sv35_info_grad as grad


def test_alignment_bounds_and_bands():
    p = np.zeros(3200)
    p[[10, 1571, 3100]] = 1
    assert grad._choose(p, 6400, 999) == 1571
    assert grad._choose(p, 6200, 999) is None
    # Center, 160 ms before and 160 ms after are disjoint contributions.
    mass = torch.zeros(1, 6400)
    mass[0, 3184], mass[0, 3200], mass[0, 3216] = 1, 2, 5
    center = torch.tensor([3200])
    with pytest.raises(ValueError):
        grad._profile(mass, center, 15)
    row = grad._profile(mass, center, 16)[0]
    summary = grad._describe(row)
    assert summary["bands"]["80-160"] == .75
    assert summary["past"] == .125
    assert summary["future"] == .625
    assert summary["q90_ms"] == summary["peak_ms"] == 160
    assert summary["center"] + sum(summary["bands"].values()) == 1


def test_actual_gradient_and_support(monkeypatch):
    # Keep the full attention radius. Use a single hidden projection for speed.
    monkeypatch.setattr(grad, "PROJECTIONS", 1)
    stats = dict(mean=[0.]*20, std=[1.]*20)
    net = bb.model("H60", 0, stats, arch="A2-160").eval().requires_grad_(False)
    rng = torch.Generator().manual_seed(304)
    net.attention.out.weight.normal_(std=.03, generator=rng)
    x = torch.randn(1, 20, 6300, generator=rng)
    p = torch.zeros(1, 3150)
    p[0, 1575] = 1

    class Inputs:
        frames = {12: 6300}

        def batch(self, ids):
            return x, torch.zeros(1), p, torch.tensor([6300])

    saved_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.no_grad():
            summary, curves = grad.measure(net, Inputs(), [12], "cpu")
        json.dumps(summary, allow_nan=False)
        assert not net.attention._forward_hooks
        assert summary["layers"]["r"]["bands"]["8000-30000"] > 0
        for k, rad in grad.RADII.items():
            profile = curves[k]
            assert np.isclose(profile.sum(), 1.)
            assert not profile[np.abs(grad.LAG) > 10*rad].any()
        # Direct input gradient of raw r should recover the stored curve.
        sample = x.clone().requires_grad_(True)
        _, info = net(sample, *Inputs().batch([12])[1:], return_details=True)
        jac, = torch.autograd.grad(info["r"][0, 1575], sample)
        expected = jac[0].abs().sum(0)[150:6151].numpy()
        np.testing.assert_allclose(curves["r"], expected/expected.sum(), atol=1e-8)
    finally:
        torch.set_num_threads(saved_threads)
