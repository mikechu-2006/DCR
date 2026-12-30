"""Local-only fixtures for the single-seed phase experiment."""

import json
import shutil

import numpy as np
import pytest

from dcr.beatsaber_pairs import load_pairs
from scripts import beatsaber_njs192_validate as v


def save(path, **obj):
    path.write_text(json.dumps(obj))


@pytest.fixture
def run(tmp_path, monkeypatch):
    source, target, base, old, new, pilot = [
        tmp_path / p
        for p in ("machine", "download", "reference", "existing", "new", "pilot")
    ]
    folder = source / "run" / "seed0"
    for path in (folder, base / "seed0", old, new, pilot):
        path.mkdir(parents=True)
    for key, value in {
        "BASE_STEP": 3,
        "TOTAL": 9,
        "STEPS": [1, 3, 9],
        "REPLAY": [3, 9],
    }.items():
        monkeypatch.setattr(v, key, value)
    n, m = 512, 20
    np.savez(
        pilot / "val.npz",
        boards=np.arange(m).astype(str),
        families=np.arange(m) // 2,
        index=np.tile(np.arange(m), 2),
        offsets=[0, m, m * 2],
        acc=np.tile(np.linspace(0.98, 0.65, m), 2),
    )
    val = load_pairs(pilot, "val")
    np.savez(old / "charts.npz", length=np.full(n + m, 20))
    np.save(old / "njs.npy", np.tile([-1.0, 1.0], (n + m) // 2).astype("f4"))
    for k in ("charts.npz", "njs.npy"):
        shutil.copyfile(old / k, new / k)
    for dest, seeds, count in ((old, [0, 1, 2], 3), (new, [0], 9)):
        for s in seeds:
            np.savez(
                dest / f"draws_{s}.npz",
                i=np.zeros(count, dtype=int),
                j=np.ones(count, dtype=int),
                y=np.zeros(count),
                seed=s,
                n_train=n,
            )
    np.savez(new / "phase_events.npz", times=[0.0, 1.0])
    metrics = dict(boards=m, pairs=m * (m - 1))
    summary = dict(
        train=dict(boards=n),
        val=metrics,
        val_sha256=v.digest(pilot / "val.npz"),
        worker_sha256={"charts.npz": v.digest(old / "charts.npz")},
    )
    save(pilot / "summary.json", **summary)
    fields = dict(
        n_train=n,
        n_val=m,
        njs_mean=16,
        njs_std=2,
        train_sha256="t",
        val_sha256=summary["val_sha256"],
        snapshot_sha256="s",
    )
    for d in [old, new]:
        files = {f.name: v.digest(f) for f in d.iterdir()}
        opts = (
            dict(pairs=3, seeds=[0, 1, 2])
            if d == old
            else dict(
                pairs=9,
                seeds=[0],
                phase_ms=20,
                prefix_pairs=3,
                baseline_manifest_sha256=v.digest(old / "manifest.json"),
            )
        )
        save(d / "manifest.json", **fields, files=files, **opts)
    sha = v.digest(old / "manifest.json")
    save(
        base / "seed0/config.json",
        seed=0,
        draws=3,
        stem=[96] * 3,
        model="H60-NJS-both",
        manifest_sha256=sha,
        sources={"original.py": "a" * 64},
    )
    d = np.arange(m) + np.random.default_rng(12).normal(scale=2.0, size=m)
    u = np.zeros(m)
    np.savez(base / "seed0/val_3.npz", d=d, u=u)
    stats = val.evaluate(d, u)
    stats["prediction_sha256"] = v.digest(base / "seed0/val_3.npz")
    save(
        base / "validation.json",
        validation=metrics,
        seeds={"0": {"3": stats}},
        manifest_sha256=sha,
    )
    save(
        folder / "config.json",
        seed=0,
        model=v.MODEL,
        draws=9,
        stem=[192, 192, 96],
        model_parameters=922947,
        manifest_sha256=v.digest(new / "manifest.json"),
        milestones=v.STEPS,
        threshold=0.4,
        lr=0.0005,
        batch=16,
        frames=128000,
        add_scale_after=100000,
        lr_warmup=9000,
        phase_ms=20,
        njs_mean=16,
        njs_std=2,
        sources={"original.py": "a" * 64, **{p: "a" * 64 for p in v.SOURCES}},
    )

    def checkpoint(step):
        path = folder / f"state_{step}.pt"
        path.write_text(f"test data {step}")
        pred = folder / f"val_{step}.npz"
        np.savez(pred, d=d, u=u)
        with (folder / "metrics.jsonl").open("a") as f:
            for name, item in (("validation", pred), ("saved", path)):
                print(
                    json.dumps(
                        dict(seed=0, event=name, seen=step, sha256=v.digest(item))
                    ),
                    file=f,
                )
        if step == 9:
            save(folder / "done.json", seed=0, seen=9, sha256=v.digest(path))

    return (
        source,
        target,
        folder,
        checkpoint,
        dict(baseline=base, data=new, base_data=old, pilot=pilot),
    )


@pytest.mark.skipif(not shutil.which("rsync"), reason="needs local rsync")
def test_staged_collection_and_optional_replays(run):
    src, target, folder, checkpoint, opts = run
    for log in v.LOGS:
        (src / log).write_text("ok")
    cfg = folder / "config.json"
    cfg.rename(folder / "pending")
    assert v.collect(str(src), target, **opts) is None
    assert all((target / name).is_file() for name in v.LOGS)
    cfg.with_name("pending").rename(cfg)
    checkpoint(1)
    report = v.collect(str(src), target, **opts)
    assert not report["complete"] and list(report["seeds"]["0"]) == ["1"]
    assert "ensemble" not in report
    checkpoint(3)
    checkpoint(9)
    report = v.collect(str(src), target, **opts)
    assert report["complete"] and report["replay"] == {}
    assert set(report["stem192_minus_96_seed0"]) == {"3", "9"}
    for diff in report["stem192_minus_96_seed0"].values():
        for field in ("acc_pp", "nll"):
            assert diff[field]["point"] == pytest.approx(0)
    out = folder.parent / "replay"
    out.mkdir()
    ids = np.arange(512)
    for step in v.REPLAY:
        np.savez(
            out / f"seed0_{step}.npz",
            ids=ids,
            d=ids,
            u=ids * 0.0,
            beta=1.0,
            sha=v.digest(folder / f"state_{step}.pt"),
        )
    report = v.collect(str(src), target, **opts)
    assert len(report["replay"]) == 2
    assert len(list((target / "replay").glob("*.npz"))) == 2
    valid = v.digest(target / "validation.json")
    (folder / "state_3.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        v.collect(str(src), target, **opts)
    assert v.digest(target / "validation.json") == valid


@pytest.mark.parametrize(
    "issue",
    [
        "phase",
        "seed",
        "prefix",
        "state",
        "prediction",
        "reference",
        "replay",
        "partial",
    ],
)
def test_reject_mismatches(run, issue):
    _, _, folder, checkpoint, opts = run
    for step in v.STEPS:
        checkpoint(step)
    if issue in ("phase", "seed"):
        path = folder / "config.json"
        cfg = v.read(path)
        cfg["phase_ms" if issue == "phase" else "seed"] = 1
        save(path, **cfg)
    elif issue == "prefix":
        path = opts["data"] / "draws_0.npz"
        np.savez(
            path,
            i=np.zeros(9, dtype=int),
            j=np.ones(9, dtype=int),
            y=np.ones(9),
            seed=0,
            n_train=512,
        )
        manifest = opts["data"] / "manifest.json"
        content = v.read(manifest)
        content["files"][path.name] = v.digest(path)
        save(manifest, **content)
    elif issue == "state":
        (folder / "state_3.pt").write_text("unmatched")
    elif issue == "prediction":
        (folder / "val_1.npz").write_text("unmatched")
    elif issue == "reference":
        (opts["baseline"] / "seed0/val_3.npz").write_text("different")
    elif issue == "partial":
        (folder / "val_3.npz").unlink()
    elif issue == "replay":
        out = folder.parent / "replay"
        out.mkdir()
        ids = np.arange(512)
        np.savez(
            out / "seed0_3.npz", ids=ids, d=ids, u=ids * 0.0, beta=1.0, sha="wrong"
        )
    with pytest.raises(ValueError):
        v.evaluate(folder.parent, **opts)
    assert not (folder.parent / "validation.json").exists()
