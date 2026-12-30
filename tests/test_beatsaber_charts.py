"""Run with python -B -m pytest tests/test_beatsaber_charts.py."""

from copy import deepcopy

import numpy as np
import pytest

from dcr.beatsaber_charts import parse_chart, standard_difficulty


INFO = {
    "_beatsPerMinute": 120,
    "_difficultyBeatmapSets": [
        {
            "_beatmapCharacteristicName": "OneSaber",
            "_difficultyBeatmaps": [{"_difficulty": "Expert"}],
        },
        {
            "_beatmapCharacteristicName": "Standard",
            "_difficultyBeatmaps": [
                {"_difficulty": "Expert", "_beatmapFilename": "Expert.dat"}
            ],
        },
    ],
}


def encode(chart, info=INFO, timing=None):
    output = parse_chart(info, chart, "Expert", timing)
    f, c, v = (output[k] for k in ("frame", "channel", "value"))
    assert f.dtype == np.int32 and c.dtype == np.uint8 and v.dtype == np.float32
    assert len(f) == len(c) == len(v) and len(f) > 0
    assert np.all(np.diff(f * 128 + c) > 0)
    assert f.min() >= 0 and f.max() < output["length"] and output["length"] % 2 == 0
    assert c.max() < 128 and np.isfinite(v).all()
    p = output["events"]
    assert p.dtype == np.int32 and len(p) == len(output["notes"])
    assert p.min() >= 0 and p.max() < output["length"] // 2
    dense = np.zeros((128, output["length"]))
    dense[c, f] = v
    assert dense[0:96:4].sum() == pytest.approx(len(p))
    return output, dense


def test_v2_bpm_bomb_crouch_and_arc():
    assert standard_difficulty(INFO, "Expert")["_beatmapFilename"] == "Expert.dat"
    chart = {
        "_version": "2.6.0",
        "_notes": [
            {
                "_type": 1,
                "_time": 3,
                "_lineIndex": 3,
                "_lineLayer": 2,
                "_cutDirection": 8,
            },
            {"_type": 3, "_time": 1, "_lineIndex": 0, "_lineLayer": 0},
            {
                "_type": 1,
                "_time": 2,
                "_lineIndex": 2,
                "_lineLayer": 1,
                "_cutDirection": 5,
            },
        ],
        "_events": [{"_type": 100, "_time": 2, "_floatValue": 60}],
        "_obstacles": [
            {"_type": 1, "_lineIndex": 1, "_duration": 2, "_width": 2, "_time": 1}
        ],
        "_sliders": [
            {
                "_headTime": 2,
                "_tailTime": 3,
                "_colorType": 1,
                "_headLineIndex": 2,
                "_headLineLayer": 1,
                "_tailLineIndex": 3,
                "_tailLineLayer": 2,
            }
        ],
    }
    o, x = encode(chart)
    np.testing.assert_allclose(o["notes"], [[1, 2, 1, 1, 5], [2, 3, 2, 1, 8]])
    assert o["arc_ends"].tolist() == [True, True]
    assert o["events"].tolist() == [50, 100]
    assert x[124, 100] == x[125, 200] == x[96, 50] == 1
    assert np.all(x[117:119, 50:200] == 1) and x[108:120].sum() == 300
    np.testing.assert_allclose(x[72:76, 100], [1, 0, 2**-0.5, 2**-0.5])
    np.testing.assert_allclose(x[92:96, 200], [1, 1, 0, 0])


def test_v3_interpolation_aggregation_and_order_invariance():
    chart = {
        "version": "3.3.0",
        "colorNotes": [
            {"b": 1.035, "d": 3, "a": 90},
            {"b": 1.035, "c": 1, "d": 8},
            {"b": 3, "d": 2},
            {"b": 3, "d": 3},
        ],
        "obstacles": [
            {"b": 1, "d": 2, "w": 1, "h": 5},
            {"b": 2, "d": 2, "w": 1, "h": 5},
        ],
    }
    o, x = encode(chart)
    assert o["events"].tolist() == [26, 26, 75, 75]
    np.testing.assert_allclose(x[0, 51:53], [0.25, 0.75])
    np.testing.assert_allclose(x[3, 51:53], [0.25, 0.75])
    assert x[49].sum() == 1 and x[50:52].sum() == 0
    assert x[0, 150] == 2 and x[2, 150] == 0
    assert o["collisions"] == o["cancellations"] == 1
    assert np.all(x[108, 50:200] == 1) and x[108:120].sum() == 450
    chart["colorNotes"].reverse()
    other, dense = encode(chart)
    np.testing.assert_equal(dense, x)
    np.testing.assert_equal(other["notes"], o["notes"])


def test_snap_slanted_window_only_when_aligned():
    chart = {
        "version": "3.2.0",
        "colorNotes": [
            {"d": 3, "a": 20},
            {"d": 3, "a": -10, "x": 2, "y": 1},
            {"d": 3, "b": 2, "a": 15},
            {"d": 3, "b": 2, "x": 1, "y": 1},
        ],
    }
    o, x = encode(chart)
    assert o["snapped"].tolist() == [True, True, False, False]
    np.testing.assert_allclose(x[2:4, 0], np.array([2, 1]) / np.sqrt(5))
    np.testing.assert_allclose(x[26:28, 0], x[2:4, 0])
    assert o["effective_angles"][2] == 15


def test_v4_indexed_data_equivalent_to_v3_including_bpm_and_slices():
    info = {
        "audio": {"bpm": 175},
        "difficultyBeatmaps": [{"characteristic": "Standard", "difficulty": "Expert"}],
    }
    timing = {
        "songFrequency": 100,
        "bpmData": [{"eb": 2, "ei": 100}, {"sb": 2, "si": 100, "eb": 5, "ei": 400}],
    }
    data = [{"x": 2, "y": 1, "d": 1}, {"c": 1, "x": 1, "d": 8}]
    chart = {
        "version": "4.0.0",
        "colorNotesData": data,
        "colorNotes": [{"b": 1}, {"b": 4, "i": 1}],
        "bombNotesData": [{"x": 3, "y": 2}],
        "bombNotes": [{"b": 2}],
        "obstaclesData": [{"x": 1, "h": 3, "w": 1, "d": 2}],
        "obstacles": [{"b": 1}],
        "arcsData": [{}],
        "arcs": [{"hb": 1, "tb": 3}],
        "chainsData": [{"tx": 2, "ty": 1, "c": 3, "s": 0.5}],
        "chains": [{"hb": 1, "tb": 3}],
    }
    equivalent = {
        "version": "3.3.0",
        "bpmEvents": [{"b": 2, "m": 60}, {"m": 120}],
        "colorNotes": [{"b": 1, **data[0]}, {"b": 4, **data[1]}],
        "bombNotes": [{"b": 2, "x": 3, "y": 2}],
        "obstacles": [{"b": 1, **chart["obstaclesData"][0]}],
        "sliders": [{"b": 1, "tb": 3, "tx": 2, "ty": 1, **data[0]}],
        "burstSliders": [
            {"b": 1, "tb": 3, "tx": 2, "ty": 1, "sc": 3, "s": 0.5, **data[0]}
        ],
    }
    o, x = encode(chart, info, timing)
    np.testing.assert_equal(x, encode(equivalent)[1])
    assert o["events"].tolist() == [25, 150]
    assert o["chain_heads"].tolist() == [True, False] and o["unattached_chains"] == 0
    assert x[123, 100] == x[123, 200] == x[122, 50] == 1
    assert x[123].sum() == 2
    with pytest.raises(ValueError, match="timing JSON"):
        encode(chart, info)
    chart["colorNotes"][0]["i"] = -1
    with pytest.raises(ValueError, match="metadata index"):
        encode(chart, info, timing)


@pytest.mark.parametrize(
    "note",
    [
        {"b": -1},
        {"x": 4},
        {"d": 9},
        {"c": 2},
        {"y": 0.5},
        {"a": float("nan")},
        {"customData": {"coordinates": [0, 1]}},
    ],
)
def test_invalid_notes(note):
    with pytest.raises(ValueError):
        encode({"version": "3.3.0", "colorNotes": [note]})


def test_reject_unmatched_difficulty_and_extensions():
    info = deepcopy(INFO)
    with pytest.raises(ValueError, match="Standard"):
        standard_difficulty(info, "Hard")
    standard_difficulty(info, "Expert")["_customData"] = {
        "_requirements": ["Mapping Extensions"]
    }
    with pytest.raises(ValueError, match="unsupported requirement"):
        encode({"version": "3.3.0", "colorNotes": [{}]}, info)


def test_legacy_untagged_v2_annotations_and_rotation_values():
    chart = {
        "_notes": [
            {
                "_time": 1,
                "_lineIndex": 1,
                "_lineLayer": 0,
                "_type": 0,
                "_cutDirection": 1,
            }
        ],
        "_events": [{"_time": 0, "_type": 14, "_value": 170100}],
    }
    assert encode(chart)[0]["events"].tolist() == [25]
    chart["_events"][0]["_value"] = 4
    with pytest.raises(ValueError, match="lane rotation"):
        encode(chart)


def test_offgrid_decoration_does_not_contribute_to_walls():
    chart = {
        "version": "3.3.0",
        "colorNotes": [{}],
        "obstacles": [{"b": 2, "x": -1, "y": 0, "d": 0.5, "w": 1, "h": -1}],
    }
    assert encode(chart)[1][108:120].sum() == 0
    chart["obstacles"][0].update(x=1, y=1)
    with pytest.raises(ValueError, match="wall size"):
        encode(chart)
