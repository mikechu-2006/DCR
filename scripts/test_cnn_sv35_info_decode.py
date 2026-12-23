import json

import numpy as np
import pytest

from scripts.cnn_sv35_info_decode import LAYERS, decode, targets


def example():
    return np.array([
        [0, 2, -1], [2000, 1, -1], [19000, 1, 20520],
        [19780, 0, -1], [19800, 3, -1], [20000, 0, -1],
        [20100, 1, -1], [20100, 3, -1], [20980, 3, -1], [25000, 2, -1],
    ], dtype=np.int32)


def sample(events, seed=0):
    p = np.bincount(np.rint(events[:, 0]/10.).astype(int)//2, minlength=1260)
    return targets(events, p, 2501, seed)


def test_labels():
    t, y = sample(example())
    np.testing.assert_array_equal(t, [1000, 1005, 1049])
    assert y["count_200ms"][0] == 1 and y["count_1s"][0] == 3
    assert y["count_20s"][0] == 5 and y["count_2to20s"][0] == 2
    assert y["same_gap_ms"][0] == 220 and y["other_gap_ms"][0] == 200
    assert y["chord_size"][1] == 2 and np.isnan(y["same_gap_ms"][1])
    np.testing.assert_array_equal(y["active_holds"], [1, 1, 0])
    assert y["remaining_hold_ms"][1] == 420 and np.isnan(y["remaining_hold_ms"][2])
    # A hold bridges both large onset gaps. No rest after the hold head.
    np.testing.assert_array_equal(y["since_rest_ms"], [1000, 1100, 1980])
    with pytest.raises(ValueError):
        targets(example(), np.zeros(1260), 2501, 0)


def test_stable_sampling():
    events = np.array([[20*i, i % 4, -1] for i in range(1251)])
    t, _ = sample(events)
    assert len(t) == 96 and np.all(np.diff(t) > 0)
    np.testing.assert_array_equal(t, sample(events)[0])
    assert np.any(t != sample(events, 1)[0])


def test_linear_fit_and_masks():
    _, y = sample(example())
    y = {k: np.tile(v, 20) for k, v in y.items()}
    features = np.zeros((60, 96), dtype=np.float32)
    features[:, 0] = y["chord_size"]
    sample_set = {name: features for name in LAYERS}
    sample_set["labels"] = y
    out = decode(sample_set, sample_set)
    assert out["probes"]["h6"]["chord_size"]["r2"] > .999
    assert out["probes"]["h12"]["same_gap_ms"]["n_train"] == 40
    assert out["probes"]["hA"]["remaining_hold_ms"]["n_val"] == 40
    assert "chord_size" not in out["probes"]["local_counts"]
    json.dumps(out, allow_nan=False)


def test_note_type_at_onset():
    from scripts.cnn_sv35_info_kind import kinds
    # Hold active at 20 ms must not be counted as another head.
    events = np.array([[0,0,80],[20,1,-1],[40,2,120],[40,3,-1]])
    got = kinds(events, np.array([0,1,2]))
    np.testing.assert_equal(got['tap_present'], [0,1,1])
    np.testing.assert_equal(got['head_present'], [1,0,1])
    np.testing.assert_equal(got['head_single'], [1,0,np.nan])
