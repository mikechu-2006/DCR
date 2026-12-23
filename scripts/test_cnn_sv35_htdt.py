import json
import numpy as np
import pandas as pd
import pytest

from scripts import cnn_sv35_htdt_data as data, cnn_sv35_htdt_plan as plan, cnn_sv35_htdt_train as run
from dcr.cnn_sv35_raster import _length, rasterize


def test_classic_modern_legacy(tmp_path):
    def record(mods, sid=10):
        obj = dict(mods=[dict(acronym=m) for m in mods], statistics=dict(perfect=9, ok=1))
        return ",".join(
            ["1", "42", "3", "17"]
            + ["0"] * 8
            + ["'" + json.dumps(obj) + "'", "0", str(sid), "0", "0", "'2025-01-01 00:00:00'", "0", "0"]
        )

    def legacy(sid, mask):
        return f"{sid},17,42,0,0,0,0,1,9,0,0,0,0,{mask},'2025-01-02 00:00:00',0"

    (tmp_path / "scores.sql").write_text(
        "INSERT INTO t VALUES ("
        + "),(".join([record(["CL", "DT", "MR"]), record(["DT"]), record(["CL", "HT", "NF"])])
        + ");\n"
    )
    (tmp_path / "osu_scores_mania_high.sql").write_text(
        "INSERT INTO t VALUES ("
        + "),(".join([legacy(10, 64), legacy(11, 256), legacy(12, 512 | 64)])
        + ");\n"
    )
    rows, report = data.source(tmp_path, pd.DataFrame({"user": [42], "chart": [17]}))
    assert report == dict(modern=1, legacy_extra=1)
    assert rows.rate.tolist() == [1, 2]
    np.testing.assert_allclose(rows.loss, data.step0.loss_of(2800, 10))


def test_merge_before_best():
    t = pd.Timestamp("2025-01-01")
    entries = [
        (1, 0, 0, 0.97),
        (1, 0, 1, 0.999),
        (1, 1, 1, 0.95),
        (2, 2, 1, 0.96),
        (2, 181, 1, 0.97),
        (1, -1, 1, 0.998),
    ]
    frame = pd.DataFrame(
        [
            dict(user=5, chart=13, rate=r, ts=t + pd.Timedelta(days=days), source=src, loss=np.log1p(-acc))
            for r, days, src, acc in entries
        ]
    )
    good, info = data.best(frame, pd.Series({5: t}))
    assert info["pre_anchor"] == 1 and info["unique"] == 5
    assert len(good) == 1 and good.rate.iloc[0] == 1 and good.n_plays.iloc[0] == 2
    assert good.loss.iloc[0] == pytest.approx(np.log(0.03))


@pytest.mark.parametrize("rate", run.SPEED)
def test_timing_and_mass(rate):
    events = np.array([[0, 0, -1], [300, 2, 600], [900, 3, 901]], np.int32)
    scaled = run.retime(events, rate)
    assert scaled[1].tolist() == [round(300 / rate), 2, round(600 / rate)]
    assert scaled[0, 2] == -1 and scaled[-1, 2] > scaled[-1, 0]
    if rate == 1:
        np.testing.assert_array_equal(scaled, events)
    for phase in range(20):
        n = _length(scaled, phase)
        p = np.zeros((n + 1) // 2, np.float32)
        rasterize(scaled, np.zeros((20, n), np.float32), p, offset=phase)
        run.pool.redistribute(p, scaled, phase, True, 0)
        target = np.zeros_like(p)
        for a, _, b in scaled:
            target[round((a + phase) / 10) // 2] += 1 if b < 0 else 0.5
            if b >= 0:
                target[round((b + phase) / 10) // 2] += 0.5
        np.testing.assert_array_equal(target, p)


def test_plans_and_rate_mix():
    assert run.TAG == plan.TAG and run.SPEED[1:] == tuple(data.RATES.values())
    if not (data.LOCAL / "mods.parquet").exists():
        pytest.skip("Requires local training extension")
    rows, cut = plan.records()
    meta = json.loads((plan.PLAN / "plans.json").read_text())
    assert plan.inventory(rows) == meta["inventory"]
    for seed in range(3):
        ref = meta["plans"][str(seed)]
        a, b, same = plan.couple(rows, cut, seed, ref["steps"][-1])
        assert (
            plan.train.plan_digest(a) == ref["baseline"] == plan.p4.manifest()["plans"][str(seed)]["sha256"]
        )
        assert same == ref["shared"] and plan.train.plan_digest(b) == ref["digest"]
        assert abs(ref["mod_mass"] - (1 - meta["inventory"]["mass"]["NM-NM"])) < 0.01
        assert all((w > 0).all() and abs(w.sum() - 1) < 1e-5 and (i != j).all() for _, i, j, y, w in b)
