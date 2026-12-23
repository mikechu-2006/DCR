"""Small deterministic checks on the data-filter and group-sampling previews."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from scripts import cnn_sv35_gap_preview as sampling
from scripts import cnn_sv35_open_bounds as bounds
from scripts import cnn_sv35_mod_preview as mods


def test_acc_boundaries():
    loss = [np.nextafter(bounds.CAP, -np.inf), bounds.CAP, np.nextafter(bounds.FLOOR, -np.inf), bounds.FLOOR]
    assert bounds.classify(loss).tolist() == ["H", "M", "M", "L"]
    with pytest.raises(ValueError):
        bounds.restore("test")


def test_masks_and_reversals(monkeypatch):
    # M, M, H, H, L, L. The harder M chart has the higher accuracy.
    monkeypatch.setattr(bounds.gap, "DRAWS", 100)
    loss = np.log1p(-np.array([0.92, 0.97, 0.996, 0.997, 0.88, 0.89]))
    frame = pd.DataFrame(
        dict(player_id_base=12, player_seg=0, beatmap_id=np.arange(6), loss=loss, band=bounds.classify(loss))
    )
    report = bounds.summarize(frame, {i: 6.0 * i for i in range(6)})
    arms = report["arms"]
    assert [arms[key]["pairs"] for key in bounds.ARMS] == [1, 6, 5, 5, 15, 13]
    assert arms["a995"]["gap6"]["rate"] == 1.0
    assert arms["paired"]["gap6"]["reversals"] == 5
    assert arms["paired"]["per10k_retained_draws"] == pytest.approx(1e4 * 5 / 13)
    assert arms["paired"]["weight"] == pytest.approx(13 * 2 / 5)
    assert arms["paired_anchor"]["weight"] == pytest.approx(6.0)
    assert arms["high_anchor"]["weight"] == pytest.approx(4.0)
    assert arms["paired"]["dan_pairs"] == arms["all"]["dan_pairs"]


@pytest.mark.parametrize("n", [2, 5, 6, 7, 9, 12])
def test_group_acceptance(n):
    i, j = np.triu_indices(n, 1)
    d = np.linspace(0, 9, n) ** 1.2
    groups = np.array(list(combinations(range(n), min(6, n))))
    in_group = np.array([np.isin(i, g) & np.isin(j, g) for g in groups])
    m = in_group.sum(1)
    for r in sampling.preferences(abs(d[i] - d[j])):
        assert np.all((r >= 0.25) & (r <= 1.0))
        a = in_group @ r / m
        exact = in_group.T @ a / in_group.sum(0)
        np.testing.assert_allclose(sampling.expected_group(r, i, j, n), exact)
        q = a / a.sum()
        # Accepted groups with within-group preferences realize the target.
        np.testing.assert_allclose(q @ (in_group * r / (a * m)[:, None]), r / r.sum())
        # Group-level importance correction restores the uniform edge law.
        np.testing.assert_allclose(q @ (in_group * (a.mean() / (a * m))[:, None]), np.ones(len(i)) / len(i))


def test_legacy_mod_masks(tmp_path, monkeypatch):
    def row(mask):
        return f"(123,4,5,0,0,0,0,0,10,0,0,0,0,{mask},'2026-01-01 00:00:00',0)"

    sql = tmp_path / "tiny.sql"
    sql.write_text(
        "INSERT INTO t VALUES " + ",".join(map(row, [0, 64, 256 | 32, 64 | 512, 64 | 1, 256 | 64])) + ";\n"
    )
    monkeypatch.setattr(mods, "RAW", sql)
    records = list(mods.matching_plays(pd.DataFrame(dict(user=[5], chart=[4]))))
    assert [r[2] for r in records] == ["DT", "HT"]
    assert records[0][-1] == pytest.approx(np.log1p(-3250 / 3300))
