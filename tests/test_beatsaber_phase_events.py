"""Compare shifted cached impulses to the original parser with a displaced clock."""

import numpy as np
from dcr import beatsaber_charts as bs
from scripts.beatsaber_phase_events import extract, raster

INFO = {
    "_beatsPerMinute": 120,
    "_difficultyBeatmapSets": [
        {
            "_beatmapCharacteristicName": "Standard",
            "_difficultyBeatmaps": [{"_difficulty": "Expert"}],
        }
    ],
}


def test_match_all_phases(monkeypatch):
    chart = {
        "version": "3.3.0",
        "bpmEvents": [{"b": 2, "m": 150}],
        "colorNotes": [
            {"b": 0, "d": 3},
            {"b": 1.035, "d": 3, "a": 90},
            {"b": 1.035, "c": 1, "d": 8},
            {"b": 3, "d": 2},
            {"b": 3, "d": 3},
        ],
        "bombNotes": [{"b": 1.5, "x": 1, "y": 1}],
        "sliders": [{"b": 0, "tb": 1.035}],
        "burstSliders": [{"b": 3, "tb": 3.7, "sc": 4}],
        "obstacles": [
            {"b": 1, "d": 2, "w": 3, "h": 1},
            {"b": 2, "d": 2, "w": 1, "h": 3},
            {"b": 0.002, "d": 0.004, "w": 1, "h": 1, "x": 3},
        ],
    }
    raw = extract(INFO, chart, "Expert")
    assert set(raw) == {"times", "channels", "values", "note_times", "walls"}
    for k in raw:
        assert raw[k].dtype == (np.uint8 if k == "channels" else np.float64)
    assert raw["walls"].shape == (7, 3)
    original = bs._clock
    for ms in range(20):

        def displaced(*args):
            convert = original(*args)
            return lambda t: convert(t) + ms / 1000

        monkeypatch.setattr(bs, "_clock", displaced)
        expected = bs.parse_chart(INFO, chart, "Expert")
        actual = raster(raw, ms)
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])
    assert 111 not in raster(raw, 0)["channel"]
    assert 111 in raster(raw, 8)["channel"]


def test_no_walls():
    raw = extract(INFO, dict(version="3.3.0", colorNotes=[{"b": 0.02}]), "Expert")
    assert raw["walls"].shape == (0, 3)
    assert raster(raw, 0)["events"].tolist() == [0]
    assert raster(raw, 5)["events"].tolist() == [1]
