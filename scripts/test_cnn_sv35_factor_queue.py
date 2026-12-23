"""Exercise the launch order and gate without touching the GPU or real results."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import cnn_sv35_factor_queue as queue


def test_stages_and_dependencies(monkeypatch, tmp_path):
    monkeypatch.setattr(queue, 'OUT', tmp_path)
    monkeypatch.setattr(queue, 'idle', lambda uid: True)
    monkeypatch.setattr(queue.time, 'sleep', lambda t: None)
    seen, finished = [], set()

    def verify(job):
        finished.add(job)
        return {"link": [0, 0]}

    def launch(job, uid):
        if job[0] == 'C':
            assert ('C30', job[1], '') in finished
        seen.append(job)
        assert uid in ('0', '1', '2')
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(queue, 'verify', verify)
    monkeypatch.setattr(queue, 'launch', launch)
    for seeds in ((1,), (0, 2)):
        queue.run(seeds, ['0', '1', '2'])
    assert len(seen) == len(set(seen)) == 39
    assert set(seen[:13]) == set(queue.jobs((1,)))
    assert set(seen[13:]) == set(queue.jobs((0, 2)))


def test_failure_blocks_further_dispatch(monkeypatch, tmp_path):
    monkeypatch.setattr(queue, 'OUT', tmp_path)
    monkeypatch.setattr(queue, 'idle', lambda uid: True)
    monkeypatch.setattr(queue.time, 'sleep', lambda t: None)
    launch = Mock(return_value=SimpleNamespace(poll=lambda: 1, returncode=1))
    monkeypatch.setattr(queue, 'launch', launch)
    with pytest.raises(RuntimeError):
        queue.run((1,), ['0'])
    assert launch.call_count == 1


def test_device_busy(monkeypatch):
    monkeypatch.setattr(queue, 'query', lambda *a: '13579, python, 256')
    assert not queue.idle("gpu")
    monkeypatch.setattr(queue, 'query', lambda uuid, key, fields:
                        '123, /usr/bin/sunshine, 185' if key == 'compute-apps' else '19600')
    assert queue.idle("gpu")
