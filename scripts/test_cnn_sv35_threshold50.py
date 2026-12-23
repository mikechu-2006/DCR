"""Check that a constant per-pair threshold reproduces each stage's fixed loss and gradients."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import cnn_sv35_threshold50_train as run
from scripts.test_cnn_sv35_midtrain import Charts


def update(net, stage, arm, limit, a):
    item = (
        [9, 2, 6],
        np.array([0, 2, 0]),
        np.array([1, 1, 2]),
        np.array([1.0, 0.0, 0.5], "f"),
        np.array([0.5, 0.3, 0.2], "f"),
    )
    args = (
        net,
        torch.optim.SGD(net.parameters(), lr=0.01),
        Charts(),
        item,
        torch.device("cpu"),
        limit,
    )
    budgets = {id(item): np.square(np.array(a, dtype="f"))}
    with run.query(arm, stage, budgets):
        if stage == "extension":
            out = run.old.joint.step(*args)
        else:
            out = run.exp.link_step(*args, variant="B")
    assert run.cnn_rf.SCALE == 0.4
    return out, torch.cat([p.grad.flatten() for p in net.parameters()])


@pytest.mark.parametrize("stage", run.exp.STAGES)
@pytest.mark.parametrize("limit", [80, 500])
def test_query(stage, limit):
    net = run.exp.base.NoSV(
        "S" if stage == "warm" else "H60", 0, dict(mean=[0.0] * 20, std=[1.0] * 20)
    )
    run.exp.attach(net, "B")
    if stage == "extension":
        run.exp.attach(net, "U")
    fixed, gf = update(deepcopy(net), stage, "Fixed60", limit, [0.4] * 3)
    dynamic, gd = update(deepcopy(net), stage, "MidB50", limit, [0.6] * 3)
    np.testing.assert_allclose(fixed, dynamic, rtol=2e-5)
    torch.testing.assert_close(gf, gd, atol=3e-6, rtol=2e-4)
    varied, gv = update(deepcopy(net), stage, "MidB50", limit, [0.1, 0.3, 0.7])
    assert abs(varied[0] - fixed[0]) > 1e-6 and not torch.allclose(gv, gf)


@pytest.mark.parametrize("seed", range(3))
def test_prefix(seed):
    if not (run.ROOT / "plans" / f"{seed}.json").is_file():
        pytest.skip("requires prepared plans")
    ref = run.job.read(run.old.MANIFEST)["plans"][str(seed)]
    draws = run.exp.schedule.unpack(run.old.PLAN / f"{seed}.npz")
    assert run.train.plan_digest(draws) == ref["digest"]
    meta, targets = run.budgets((None, None, ref, draws, None, {}), seed)
    assert len(targets) == len(draws)
    assert sum(map(len, targets.values())) == ref["views"][-1]
    for stage in run.exp.STAGES:
        path = run.old.ROOT / ("V" if stage == "extension" else "B") / str(seed)
        if stage != "extension":
            path /= stage
        run.validate_config(
            run.job.read(path / "config.json"), meta["stages"][stage]["config"]
        )


def test_family_bootstrap():
    from types import SimpleNamespace
    from scripts.cnn_sv35_threshold50_eval import family_intervals

    ds = SimpleNamespace(
        ia=np.array([0, 0, 2]), ib=np.array([1, 2, 3]), weight=np.array([2.0, 5.0, 3.0])
    )
    family = np.array([9, 9, 11, 11])
    values = {"A": np.array([1.0, 1.0, -1.0]), "B": np.zeros(3)}
    out = family_intervals(ds, family, values, [("A", "B"), ("B", "A")])
    np.testing.assert_allclose(out["A-B"], [-1.0, 1.0])
    np.testing.assert_allclose(out["B-A"], [-1.0, 1.0])


def test_no_fit_on_test(monkeypatch):
    from scripts import cnn_sv35_threshold50_eval as ev
    from scripts.test_cnn_sv35_du_summary import synthetic

    cv, d, rng = synthetic()
    pred = {
        arm: np.stack([d + rng.normal(0, 0.2, len(d)), rng.normal(0, 0.1, len(d))])
        for arm in run.ARMS
    }
    val = cv.val
    _, locked = ev.metrics(val, cv.family, pred, None)
    val.split = "test"
    monkeypatch.setattr(ev.e.budget, "fit", lambda *args: pytest.fail("test fit"))
    fields, fit = ev.metrics(val, cv.family, pred, locked)
    assert fit is None
    for name, (d, u) in pred.items():
        sign = np.sign(d[val.ib] - d[val.ia])
        np.testing.assert_array_equal(fields[name + ".acc"], (1 + sign) / 2 == val.y)
