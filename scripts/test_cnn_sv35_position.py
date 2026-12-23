import pytest

from scripts import cnn_sv35_position_train as t
from scripts import test_cnn_sv35_depth_train as shared


@pytest.mark.parametrize("arm", t.ARMS)
def test_position_run(arm, tmp_path, monkeypatch):
    # Exercise the D0 test's four-stage toy training and LN evaluation checks.
    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(t.ref, "run", t.run)
    monkeypatch.setattr(t.ref, "ARMS", {arm: (0, True)})
    shared.test_depth_run(arm, tmp_path, monkeypatch)
    info = t.job.read(tmp_path/arm/"Old90/1/config.json")
    assert info["parallel_blocks"] == list(t.ARMS[arm])


@pytest.mark.parametrize("arm", ["S", "H60"])
def test_matching_start(arm):
    stats = dict(mean=[0.]*20, std=[1.]*20)
    base = t.ref.depth.build(arm, 1, stats, extra=0)
    for variant, indices in (("Pre160", [5,6]), ("Post160", [11,12])):
        net = t.build(arm, 1, stats, position=variant)
        assert t.job.rf.old.state_digest(net) == t.job.rf.old.state_digest(base)
        assert net.field == base.field
        assert [i for i,block in enumerate(net.local.blocks,1)
                if getattr(block.temporal,"near",None) == 8] == indices
