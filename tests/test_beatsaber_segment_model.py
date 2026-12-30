import torch
from dcr.beatsaber_njs192 import BeatSaberNJS192
from dcr.beatsaber_segment import read_windows


def test_read_windows_matches_masked_whole_forward_and_gradients():
    torch.manual_seed(0)
    model = BeatSaberNJS192()
    with torch.no_grad():
        model.njs_slope.fill_(0.03)
        model.u_head.weight.normal_(std=0.02)
    x = torch.randn(2, 128, 128)
    lengths = torch.tensor([128, 92])
    njs = torch.tensor([1.0, -1.0])
    owner = torch.tensor([1, 0, 1])
    pos = torch.tensor([[1, 2, 2, 4], [7, 7, 8, 0], [21, 22, 23, 0]])
    weights = torch.tensor([[1.0, 1, 1, 1], [1.0, 1, 1, 0], [1.0, 1, 1, 0]])
    mass = torch.zeros(2, 64)
    out = read_windows(model, (x, mass, lengths, njs), owner, pos, weights, True)
    independent = torch.zeros(3, 64).scatter_add_(1, pos, weights)
    target = torch.stack(model(x[owner], independent, lengths[owner], njs[owner]), 1)
    torch.testing.assert_close(out, target, atol=1e-5, rtol=1e-4)
    for a, b in zip(
        torch.autograd.grad(out.sum(), tuple(model.parameters())),
        torch.autograd.grad(target.sum(), tuple(model.parameters())),
    ):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
