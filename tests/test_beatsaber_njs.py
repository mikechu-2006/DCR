"""Checks for the two NJS paths on the Beat Saber H60."""

import pytest
import torch

from dcr.beatsaber_model import BeatSaberH60
from dcr.beatsaber_njs import BeatSaberNJS


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(31)
    x = torch.randn(2, 128, 240, generator=g)
    x[0, :, 138:] = float("nan")
    mass = torch.zeros(2, 120)
    mass[0, [0, 24, 68]] = torch.tensor([1.0, 3.0, 1.0])
    mass[1, [5, 65, 119]] = 1
    return x, mass, torch.tensor([138, 240]), torch.tensor([-1.25, 0.75])


def initialized(cls):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        model = cls()
        return model, torch.get_rng_state()


@torch.no_grad()
def test_matches_frozen_pilot_at_initialization(batch):
    pilot, rng = initialized(BeatSaberH60)
    net, actual_rng = initialized(BeatSaberNJS)
    assert torch.equal(actual_rng, rng)
    assert net.conv1.weight.shape == (96, 129, 5)
    assert net.conv1.weight[:, 128].count_nonzero() == 0
    assert net.njs_slope.item() == 0
    for name, param in pilot.named_parameters():
        actual = net.get_parameter(name)
        if name == "conv1.weight":
            actual = actual[:, :128]
        assert torch.equal(actual, param)
    a, b, ref = pilot(*batch[:3], return_details=True)
    d, u, info = net(*batch, return_details=True)
    torch.testing.assert_close(d, a)
    torch.testing.assert_close(u, b)
    for key in ("r", "w"):
        torch.testing.assert_close(info[key], ref[key])
    assert not info["shift"].any()


def test_both_njs_paths_receive_gradients_on_first_pair(batch):
    net, _ = initialized(BeatSaberNJS)
    d, u, info = net(*batch, use_u=False, return_details=True)
    assert not u.requires_grad and not u.any()
    info["r"].retain_grad()
    (d[1] - d[0]).backward()
    assert net.u_head.weight.grad is None
    torch.testing.assert_close(net.njs_slope.grad, batch[3][1] - batch[3][0])
    grad = net.conv1.weight.grad[:, 128]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    torch.testing.assert_close(info["r"].grad[0], -info["w"][0])
    torch.testing.assert_close(info["r"].grad[1], info["w"][1])


@torch.no_grad()
def test_shift_only_affects_chart_difficulty_and_padding_is_masked(batch):
    net, _ = initialized(BeatSaberNJS)
    x, mass, lengths, njs = batch
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(10)
        net.conv1.weight[:, 128].normal_(std=0.05)
        net.attention.out.reset_parameters()
        net.u_head.reset_parameters()
    seen = []
    hook = net.conv1.register_forward_pre_hook(
        lambda _, args: seen.append(args[0][:, 128].clone())
    )
    a, b, ref = net(*batch, return_details=True)
    hook.remove()
    valid = torch.arange(x.shape[-1])[None, :] < lengths[:, None]
    torch.testing.assert_close(seen[0], njs[:, None] * valid)
    net.njs_slope.fill_(0.7)
    d, u, info = net(*batch, return_details=True)
    torch.testing.assert_close(info["shift"], 0.7 * njs)
    torch.testing.assert_close(d, a + info["shift"])
    torch.testing.assert_close(u, b)
    for key in ("r", "w"):
        torch.testing.assert_close(info[key], ref[key])
        assert not info[key][0, 69:].any()
    d0, u0 = net(x[:1, :, :138], mass[:1, :69], lengths[:1], njs[:1])
    torch.testing.assert_close(d[:1], d0)
    torch.testing.assert_close(u[:1], u0)


def test_invalid_njs(batch):
    net, _ = initialized(BeatSaberNJS)
    for njs in (torch.zeros(2, 1), torch.tensor([float("nan"), 0.0])):
        with pytest.raises(ValueError, match="NJS"):
            net(*batch[:3], njs)
