"""Offline validation on synthetic charts with no account or test data."""

import json

import numpy as np
import pytest

from dcr.beatsaber_pairs import load_pairs
from scripts.beatsaber_njs_validate import digest, evaluate


@pytest.fixture
def experiment(tmp_path):
    folder, data, pilot = (tmp_path / p for p in ("run", "worker", "pilot"))
    raw = tmp_path / "raw.jsonl"
    pilot.mkdir()
    data.mkdir()
    n = 20
    np.savez(
        pilot / "val.npz",
        boards=[str(k) for k in range(n)],
        families=np.arange(n) // 2,
        index=np.tile(np.arange(n), 2),
        offsets=[0, n, 2 * n],
        acc=np.tile(np.linspace(0.98, 0.65, n), 2),
    )
    np.savez(data / "charts.npz", length=np.full(n + 2, 20))
    np.save(data / "njs.npy", np.tile([-1, 1], 11).astype(np.float32))
    for seed in range(3):
        np.savez(
            data / f"draws_{seed}.npz",
            seed=seed,
            n_train=2,
            i=[0, 1, 0],
            j=[1, 0, 1],
            y=[1, 0, 1],
        )
    files = {p.name: digest(p) for p in data.iterdir()}
    sha = digest(pilot / "val.npz")
    (pilot / "summary.json").write_text(
        json.dumps(
            dict(
                train=dict(boards=2),
                val=dict(boards=n, pairs=n * (n - 1)),
                val_sha256=sha,
                worker_sha256={"charts.npz": files["charts.npz"]},
            )
        )
    )
    manifest = data / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                pairs=3,
                seeds=[0, 1, 2],
                n_train=2,
                n_val=n,
                files=files,
                val_sha256=sha,
                njs_mean=16,
                njs_std=2,
            )
        )
    )
    raw.write_text(
        "".join(
            json.dumps(dict(id=str(k), Stars=k, PredictedAcc=0.7 + 0.01 * k)) + "\n"
            for k in reversed(range(n))
        )
    )
    for seed in range(3):
        directory = folder / f"seed{seed}"
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(
            json.dumps(
                dict(
                    seed=seed,
                    draws=3,
                    model="H60-NJS-both",
                    threshold=0.4,
                    milestones=[1, 3],
                    batch=16,
                    lr=0.0005,
                    frames=180000,
                    add_scale_after=1,
                    manifest_sha256=digest(manifest),
                    sources={"past_revision.py": "0" * 64},
                )
            )
        )
    return folder, data, pilot, raw


def test_partial_then_complete(experiment):
    folder, data, pilot, raw = experiment
    val = load_pairs(pilot, "val")
    d = [
        np.random.default_rng(k).permutation(20) + np.arange(20) * 0.4 for k in range(3)
    ]
    u = [np.linspace(-0.1 * k, 0.1 * k, 20) for k in range(3)]
    np.savez(folder / "seed2/val_1.npz", d=d[2], u=np.zeros(20))
    for k in range(2):
        np.savez(folder / f"seed{k}/val_3.npz", d=d[k], u=u[k])
    report = evaluate(*experiment)
    assert not report["complete"] and not report["ensemble"]
    assert "sensitivity" not in report
    assert report["seeds"]["2"]["1"]["u_std"] == 0
    assert report["local_source_mismatches"] == ["past_revision.py"]
    np.savez(folder / "seed2/val_3.npz", d=d[2], u=u[2])
    report = evaluate(*experiment)
    assert report == json.loads((folder / "validation.json").read_text())
    assert report["complete"] and list(report["ensemble"]) == ["3"]
    expected = val.evaluate(np.mean(d, axis=0), np.mean(u, axis=0))
    for name in ("acc_record", "spearman_lw", "nll"):
        assert report["ensemble"]["3"][name] == pytest.approx(expected[name])
        values = [r["3"][name] for r in report["seeds"].values()]
        spread = report["seed_stats"]["3"][name]
        assert spread["mean"] == pytest.approx(np.mean(values))
        assert spread["sd"] == pytest.approx(np.std(values, ddof=1))
    assert report["ensemble"]["3"]["u_std"] == pytest.approx(np.std(np.mean(u, axis=0)))
    acc = report["sensitivity"]["acc"]
    assert acc["raw_stars"] == 1 and acc["raw_predicted_acc"] == 0
    assert acc["H60"] == pytest.approx(expected["acc_record"])
    assert report["sensitivity"]["draws"] == 2000


@pytest.mark.parametrize(
    "issue",
    ["scale", "mismatched_seed", "protocol", "val", "features", "train_leak", "log"],
)
def test_reject_mismatches(experiment, issue):
    folder, data, pilot, _ = experiment
    cfg = folder / "seed1/config.json"
    if issue == "scale":
        np.savez(folder / "seed0/val_1.npz", d=np.arange(20), u=np.full(20, 0.1))
    elif issue in {"protocol", "mismatched_seed"}:
        changes = {"lr": 0.0003} if issue == "protocol" else {"seed": 2}
        cfg.write_text(json.dumps({**json.loads(cfg.read_text()), **changes}))
    elif issue == "val":
        (pilot / "val.npz").write_bytes(b"tampered")
    elif issue == "features":
        np.save(data / "njs.npy", np.ones(22))
    elif issue == "log":
        np.savez(folder / "seed0/val_1.npz", d=np.arange(20), u=np.zeros(20))
        (folder / "seed0/metrics.jsonl").write_text(
            json.dumps(dict(seed=0, seen=1, event="validation", sha256="0" * 64)) + "\n"
        )
    else:
        filepath = data / "draws_0.npz"
        np.savez(filepath, seed=0, n_train=2, i=[0, 2, 0], j=[1, 0, 1], y=[1, 0, 1])
        manifest = data / "manifest.json"
        config = json.loads(manifest.read_text())
        config["files"][filepath.name] = digest(filepath)
        manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        evaluate(*experiment)
    assert not (folder / "validation.json").exists()


def test_matched_stem_uses_reference_config(experiment):
    folder, data, pilot, raw = experiment
    candidate = folder.with_name("stem64")
    for seed in range(3):
        base = folder / f"seed{seed}/config.json"
        cfg = json.loads(base.read_text())
        cfg.update(
            stem=[96, 96, 96],
            model_parameters=676515,
            torch="test",
            njs_mean=16,
            njs_std=2,
        )
        base.write_text(json.dumps(cfg))
        new = candidate / f"seed{seed}"
        new.mkdir(parents=True)
        cfg.update(
            stem=[64, 64, 96], model_parameters=614851, model="H60-NJS-both-stem64"
        )
        for path in ["dcr/beatsaber_njs64.py", "scripts/beatsaber_njs64_train.py"]:
            cfg["sources"][path] = "1" * 64
        (new / "config.json").write_text(json.dumps(cfg))
        d = np.random.default_rng(seed).normal(size=20)
        np.savez(base.parent / "val_3.npz", d=d, u=np.zeros(20))
        if seed == 0:
            np.savez(new / "val_3.npz", d=d, u=np.zeros(20))
    frozen = evaluate(*experiment)
    report = evaluate(candidate, data, pilot, raw, baseline=folder)
    assert not report["complete"] and report["replay"] == {}
    assert report["stem64_minus_96"] == {}
    assert report["seeds"]["0"]["3"]["nll"] == frozen["seeds"]["0"]["3"]["nll"]
    with pytest.raises(ValueError, match="separate"):
        evaluate(*experiment, baseline=folder)
    with pytest.raises(ValueError, match="Unexpected config"):
        evaluate(candidate, data, pilot, raw)
    for key, value in [
        ("lr", 0.001),
        ("stem", [96] * 3),
        ("milestones", [2, 3]),
        ("model_parameters", 676515),
        ("sources", {**cfg["sources"], "past_revision.py": "2" * 64}),
    ]:
        (new / "config.json").write_text(json.dumps({**cfg, key: value}))
        with pytest.raises(ValueError, match="Unmatched 64/96"):
            evaluate(candidate, data, pilot, raw, baseline=folder)
    assert json.loads((folder / "validation.json").read_text()) == frozen


def test_stem_pairing_matches_existing_package_intervals(experiment):
    from scripts.beatsaber_njs_pairwise import compare
    from scripts.beatsaber_sensitivity import resample

    _, _, pilot, _ = experiment
    v = load_pairs(pilot, "val")
    rng = np.random.default_rng(17)
    a, b = [(rng.normal(size=20), rng.normal(scale=0.1, size=20)) for _ in range(2)]
    sa, sb = v.evaluate(*a), v.evaluate(*b)
    report = compare(v, a, b, sa, sb)
    acc = resample(v, dict(a=a[0], b=b[0]))["H60_minus_reference_pp"]["b"]
    np.testing.assert_allclose(report["acc_pp"]["range95"], acc["range95"], atol=1e-12)
    assert report["acc_pp"]["point"] == pytest.approx(acc["point"])
    assert report["nll"]["point"] == pytest.approx(sa["nll"] - sb["nll"])
    with pytest.raises(ValueError, match="contributions"):
        compare(v, a, b, sa, {**sb, "nll": sb["nll"] + 0.01})


def test_replay_checks_optional_predictions(tmp_path):
    from scripts.beatsaber_njs_validate import replay_checks

    assert replay_checks(tmp_path, 2470) == {}
    state = tmp_path / "seed1/state_300000.pt"
    state.parent.mkdir()
    state.write_bytes(b"weights")
    out = tmp_path / "replay/seed1_300000.npz"
    out.parent.mkdir()
    ids = np.random.default_rng(20261228).choice(2470, 512, replace=False)
    values = dict(ids=ids, d=np.ones(512), u=np.zeros(512), beta=1.0, sha=digest(state))
    np.savez(out, **values)
    assert replay_checks(tmp_path, 2470) == {out.name: digest(out)}
    for key, value in [
        ("ids", ids + 1),
        ("u", np.ones(512)),
        ("d", np.full(512, np.nan)),
        ("sha", "bad"),
    ]:
        np.savez(out, **{**values, key: value})
        with pytest.raises(ValueError, match="Invalid training-chart replay"):
            replay_checks(tmp_path, 2470)
