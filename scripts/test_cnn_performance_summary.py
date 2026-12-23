"""Synthetic five-arm checks for the P4 Performance summary."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from dcr.cnn_performance_eval import evaluate  # noqa: E402
from scripts import cnn_performance_summary as summary  # noqa: E402


class PerformanceSummaryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        cache = self.root / "index.json"
        cache.write_text(json.dumps({"split_sha256": "p4"}))
        val = EvalSet(pd.DataFrame(dict(
            split="val", player_id=[1, 1, 1, 2, 2, 3], player_id_base=[1, 1, 1, 2, 2, 3],
            beatmap_id=[2, 3, 4, 2, 3, 5], loss=np.log([.04, .01, .05, .04, .07, .05]))), "val")
        train = pd.DataFrame(dict(split="train", player_id=[5, 5], player_id_base=[5, 5],
                                  beatmap_id=[10, 11], loss=np.log([.05, .02])))
        for name, result in (("development_rows", val.rows), ("validation_set", val)):
            mock = patch.object(summary, name, return_value=result)
            mock.start()
            self.addCleanup(mock.stop)
        self.expected = {arm: [] for arm in summary.ARMS}
        rng = np.random.default_rng(73)
        for seed in summary.SEEDS:
            steps, views = summary.data.SCHEDULES[seed][0]
            for arm, (objective, power) in summary.ARMS.items():
                dest = self.root / str(seed) / arm
                dest.mkdir(parents=True)
                charts = {i: (rng.uniform(0., .2, 6), np.ones(6)) for i in val.ids}
                metrics, table = evaluate(train, val, charts, power, baseline=arm == "A")
                if arm == "A":
                    metrics["bt_scalar"] = {
                        str(p): dict(scale=.1 * p, loo_mae_pp=p + seed, loo_rmse_pp=p + seed + 1,
                                     loo_bias_pp=.01, loo_clip_fraction=0.) for p in (1, 2)
                    }
                self.expected[arm].append(metrics)
                scores = dest / "val_scores.csv"
                table.iloc[::-1].to_csv(scores, index=False)
                final = dest / "final.pt"
                final.write_bytes(f"synthetic {seed} {arm}".encode())
                config = dict(
                    arm=arm, seed=seed, steps=steps, views=views, init_sha256=f"init_{seed}",
                    schedule_sha256=summary.data.PLAN_DIGESTS[seed], observations_sha256=f"obs_{seed}",
                    split_sha256="p4", cache_sha256=summary.digest(cache), sources={"model": "fixed"},
                    precision="bf16", max_frames=8000, objective=objective, power=power,
                    tau=.01 if objective == "logistic" else None,
                )
                row = dict(config=config, metrics=metrics, checkpoint_sha256=summary.digest(final),
                           val_scores_sha256=summary.digest(scores))
                (dest / "result.json").write_text(json.dumps(row))

    def test_means_deltas_and_cli(self):
        argv = ["summary", "--run-dir", str(self.root), "--cache-dir", str(self.root)]
        with patch.object(sys, "argv", argv), patch("builtins.print"):
            summary.main()
        report = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["loo_records"], 5)
        self.assertEqual(set(report["full_minus_common"]), set("BCDE"))
        self.assertEqual(set(report["deltas_vs_A"]), set("BCDE"))
        self.assertEqual(set(report["deltas_vs_calibrated_A"]), set("BCDE"))
        for p in (1, 2):
            self.assertEqual(report["bt_scalar_means"][str(p)]["loo_mae_pp"], p + 1)
        for arm, records in self.expected.items():
            nll = [r["nll"] for r in records]
            self.assertAlmostEqual(report["means"][arm]["nll"], np.mean(nll))
            primary = "bt04" if arm == "A" else "integrated"
            self.assertAlmostEqual(report["readout_means"][arm][primary]["nll"], np.mean(nll))
            if arm != "A":
                expected = np.array(nll) - [r["nll"] for r in self.expected["A"]]
                delta = report["deltas_vs_A"][arm]["nll"]
                np.testing.assert_allclose(delta["by_seed"], expected)
                self.assertAlmostEqual(delta["mean"], expected.mean())
                self.assertEqual(len(delta["ci_95"]), 2)
                p = summary.ARMS[arm][1]
                calibrated = report["deltas_vs_calibrated_A"][arm]
                self.assertEqual(calibrated["power"], p)
                for key in ("mae_pp", "rmse_pp"):
                    field = f"loo_{key}"
                    diff = [r[field] - a["bt_scalar"][str(p)][field]
                            for r, a in zip(records, self.expected["A"], strict=True)]
                    np.testing.assert_allclose(calibrated[field]["by_seed"], diff)
                    self.assertAlmostEqual(calibrated[field]["mean"], np.mean(diff))
                    change = [r[f"loo_{key}"] - r[f"common_{key}"] for r in records]
                    actual = report["full_minus_common"][arm][key]
                    np.testing.assert_allclose(actual["by_seed"], change)
                    self.assertAlmostEqual(actual["mean"], np.mean(change))

    def test_reject_unmatched_endpoints(self):
        dest = self.root / "0/B"
        path = dest / "result.json"
        original = path.read_text()
        for field in ("init_sha256", "observations_sha256", "sources", "schedule_sha256",
                      "views", "steps", "seed", "arm", "cache_sha256", "split_sha256",
                      "objective", "precision", "max_frames", "power"):
            row = json.loads(original)
            row["config"][field] = "other"
            path.write_text(json.dumps(row))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                summary.summarize(self.root, self.root)
        for field in ("nll", "beta", "accuracy", "loo_records"):
            row = json.loads(original)
            row["metrics"][field] += .1
            path.write_text(json.dumps(row))
            with self.subTest(field=field), self.assertRaises(ValueError):
                summary.summarize(self.root, self.root)
        path.write_text(original)
        for name in ("val_scores.csv", "final.pt"):
            file = dest / name
            value = file.read_bytes()
            file.write_bytes(value + b"changed")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "sha256"):
                summary.summarize(self.root, self.root)
            file.write_bytes(value)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            summary.summarize(self.root, self.root)


if __name__ == "__main__":
    unittest.main()
