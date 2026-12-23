"""Check paired weighting and complete exclusion of the query account."""

import numpy as np
import torch

from scripts import cnn_sv35_mid_agreement as agreement, cnn_sv35_mid_online as online


def test_cross_account():
    key = np.array([9, 9, 9, 9, 8])
    account = np.array([2, 1, 2, 3, 2])
    w = np.array([1.0, 3.0, 2.0, 4.0, 1.0])
    direction = np.array([-1.0, 1.0, 1.0, -1.0, 1.0])
    mass, vote = agreement.others(key, account, w, direction)
    for k in range(len(key)):
        other = (key == key[k]) & (account != account[k])
        assert mass[k] == w[other].sum()
        assert vote[k] == (w[other] * direction[other]).sum()


def test_paired_observer():
    # Mid fixes the first pair, breaks the second, preserves the third.
    pred = torch.tensor(
        [[0.0, 0.0, 0.0]] * 3 + [[1.0, 0.2, -1.0], [1.0, -0.1, -1.0], [1.0, 0.3, 2.0]],
        requires_grad=True,
    )
    y = torch.tensor([1.0, 0.0, 1.0])
    w = torch.tensor([0.5, 0.3, 0.2])
    link = torch.tensor([0.08, 0.07])
    stats = online.observe(pred, link, y, w).sum(0)
    np.testing.assert_allclose(stats[:5], [1.0, 0.5, 0.7, 0.5, 0.3], atol=1e-7)
    for col, mix in [(5, 0.0), (6, 1.0)]:
        loss = online.m.objective(pred, link, y, w, mix)
        penalty = online.m.exp.link_logits(torch.zeros(1), "B", link)[1]
        np.testing.assert_allclose(
            stats[col], float((loss - penalty).detach()), atol=1e-7
        )
    assert pred.grad is None
