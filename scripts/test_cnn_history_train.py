"""CPU regression tests for CNN training, using only small synthetic charts."""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_train as train  # noqa: E402


CPU = torch.device("cpu")


class SyntheticCache:
    """Odd lengths form two microbatches with either frame budget below."""

    def __init__(self):
        self.frames = dict(zip(range(10, 19), [81, 83, 89, 99, 190, 195, 75, 77, 120]))
        self.calls = []
        g = torch.Generator().manual_seed(10)
        self.x = torch.randn(9, 20, 200, generator=g)
        self.hist = torch.randint(0, 2, (9, 12, 200), generator=g).float()

    def batch(self, ids):
        self.calls.append((tuple(ids), torch.is_grad_enabled()))
        rows = [i - 10 for i in ids]
        lengths = torch.tensor([self.frames[i] for i in ids])
        width = (int(lengths.max()) + 19) // 20 * 20
        valid = torch.arange(width) < lengths[:, None]
        x = self.x[rows, :, :width] * valid[:, None]
        hist = self.hist[rows, :, :width] * valid[:, None]
        return x, hist, valid[:, ::2].float(), lengths


def item(step=0):
    # Deliberately unsorted, with repeated endpoints, unequal weights and ties.
    ids = [15, 12, 10, 14, 13, 11]
    ia, ib = np.triu_indices(len(ids), 1)
    y = ((np.arange(len(ia)) + step) % 3).astype(np.float32) / 2
    weights = np.arange(1, len(ia) + 1, dtype=np.float32)
    return ids, ia, ib, y, weights / weights.sum()


def load(path):
    return torch.load(path, map_location=CPU, weights_only=True)


class TestRunLocks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def lock(self, stage, arms, seed=0):
        args = SimpleNamespace(run_dir=self.root, seed=seed, stage=stage, arms=arms)
        return train.run_lock(args)

    def assert_blocked(self, stage, arms):
        with self.assertRaises(BlockingIOError), self.lock(stage, arms):
            self.fail(f"Concurrent write allowed for {stage}/{arms}")

    def test_parallel_arms_and_separate_stages(self):
        with (self.lock("joint", "A"), self.lock("joint", "BC"), self.lock("joint", "DE"),
              self.lock("frozen", "BC"), self.lock("joint", "ABCDE", seed=1)):
            self.assert_blocked("joint", "A")
            self.assert_blocked("joint", "CE")
            self.assert_blocked("frozen", "C")
        with self.lock("joint", "ABCDE"), self.lock("frozen", "BCDE"):
            pass

    def test_exclusive_stages_in_both_orders(self):
        for exclusive in ("warm", "all", "test"):
            with self.subTest(stage=exclusive):
                with self.lock(exclusive, "A"), self.lock("warm", "A", seed=1):
                    for stage in ("joint", "frozen", "warm", "all", "test"):
                        self.assert_blocked(stage, "B")
                for stage in ("joint", "frozen"):
                    with self.lock(stage, "B"):
                        self.assert_blocked(exclusive, "A")

    def test_partial_acquisition_and_exception_release(self):
        with self.lock("joint", "DE"):
            # The request may take B and C before reaching the occupied D.
            self.assert_blocked("joint", "BCD")
            with self.lock("joint", "BC"):
                self.assert_blocked("joint", "D")
            with self.assertRaisesRegex(RuntimeError, "interrupted"), self.lock("joint", "ABC"):
                raise RuntimeError("interrupted")
            with self.lock("joint", "ABC"):
                self.assert_blocked("joint", "E")
        # Neither failed acquisition nor a body exception may leak a seed lock.
        with self.lock("all", "ABCDE"):
            pass


class TestTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        self.cache = SyntheticCache()

    def test_replay_matches_single_pass_update(self):
        ids, ia, ib, y, weights = batch = item()
        for arm in "ABCDE":
            with self.subTest(arm=arm):
                direct = train.CNNHistory(arm, query_chunk=3)
                if direct.history is not None:
                    # Exercise gradients inside the memory, beyond the zero gate.
                    with torch.no_grad():
                        direct.history.gate.weight.fill_(0.03)
                replay = train.CNNHistory(arm, query_chunk=3)
                replay.load_state_dict(direct.state_dict())
                # Check the score order and BT sign independently of grouping.
                with torch.no_grad():
                    scores = direct(*self.cache.batch(ids))
                    expected = F.binary_cross_entropy_with_logits(
                        scores[ib] - scores[ia], torch.from_numpy(y),
                        weight=torch.from_numpy(weights), reduction="sum")
                self.cache.calls.clear()
                one = train.optimizer_for(direct, "joint")
                two = train.optimizer_for(replay, "joint")
                measured = train.train_step(direct, one, self.cache, batch, CPU, 2000)
                self.assertAlmostEqual(measured[0], expected.item(), places=5)
                groups = [(10, 11, 12, 13), (14, 15)]
                self.assertEqual(self.cache.calls, [(g, True) for g in groups])
                self.cache.calls.clear()
                repeated = train.train_step(replay, two, self.cache, batch, CPU, 400)
                self.assertEqual(self.cache.calls,
                                 [(g, grad) for grad in (False, True) for g in groups])
                np.testing.assert_allclose(measured, repeated, atol=1e-5, rtol=1e-4)
                for a, b in zip(direct.parameters(), replay.parameters()):
                    torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-4)
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
                self.assertEqual({v["step"].item() for v in two.state.values()}, {1})

    def test_cached_features_with_partial_overlap_and_padding(self):
        model = train.CNNHistory("C")
        model.local.requires_grad_(False)
        optimizer = train.optimizer_for(model, "frozen")
        frozen = {}
        with mock.patch.object(model.local, "forward", wraps=model.local.forward) as local:
            train.forward(model, self.cache, [10, 12], CPU, frozen)
            train.train_step(model, optimizer, self.cache, item(), CPU, 400, frozen=frozen)
            # First two charts cached, then two misses per group. Replay hits only.
            self.assertEqual([call.args[0].size(0) for call in local.call_args_list], [2, 2, 2])
            check_ids = [15, 10, 12]
            cached = train.forward(model, self.cache, check_ids, CPU, frozen)
            self.assertEqual(local.call_count, 3)
        for i, (h, d) in frozen.items():
            self.assertEqual(h.shape, ((self.cache.frames[i] + 1) // 2, 96))
            self.assertEqual(d.shape, (h.size(0),))
            self.assertFalse(h.requires_grad or d.requires_grad)
        self.assertTrue(all(p.grad is None for p in model.local.parameters()))
        self.assertTrue(model.history.gate.weight.count_nonzero())
        fresh = train.forward(model, self.cache, check_ids, CPU)
        torch.testing.assert_close(cached, fresh, atol=1e-5, rtol=1e-4)

    def test_stages_recovery_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            self._run_stages(Path(directory))

    def _run_stages(self, root):
        # Compress the view clock to a handful of steps, preserving every
        # validation boundary and the overlap of the frozen and joint paths.
        seen = np.array([0, 50005, 100009, 125013, 150014, 200015, 250018, 300021])
        plan = [item(i) for i in range(len(seen) - 1)]
        val = train.EvalSet(pd.DataFrame({
            "split": ["val"] * 3, "player_id": [1] * 3, "player_id_base": [1] * 3,
            "beatmap_id": [16, 17, 18], "loss": [0.04, 0.08, 0.01],
        }), "val")
        ctx = (self.cache, plan, seen, CPU, val, {"schedule_sha256": train.plan_digest(plan)})
        args = SimpleNamespace(seed=0, run_dir=root / "full", max_frames=400, query_chunk=3)
        run = args.run_dir / "0"
        train.train_stage(args, ctx, "warm", "A")
        warm_path = run / "warm/A/final.pt"
        warm = load(warm_path)
        self.assertEqual(warm["step"], 2)
        train.train_stage(args, ctx, "frozen", "D", frozen={})
        frozen = load(run / "frozen/D/final.pt")
        self.assertEqual(frozen["step"], 4)
        for key, value in warm["model"].items():
            self.assertTrue(torch.equal(frozen["model"][key], value))
        self.assertTrue(frozen["model"]["history.gate.weight"].count_nonzero())
        train.train_stage(args, ctx, "joint", "D")
        full = load(run / "joint/D/final.pt")
        self.assertEqual((full["config"]["start"], full["step"]), (2, 7))
        self.assertTrue(any(not torch.equal(full["model"][k], v)
                            for k, v in warm["model"].items()))
        self.assertEqual(full["config"]["warm_sha256"], train.digest(warm_path))

        # Start with only the shared checkpoint, interrupt after the first
        # optimizer step and restore in a fresh model and optimizer.
        args.run_dir = root / "resume"
        branch = args.run_dir / "0/joint/D"
        resume_warm = args.run_dir / "0/warm/A"
        resume_warm.mkdir(parents=True)
        shutil.copyfile(warm_path, resume_warm / "final.pt")
        real_step = train.train_step

        def interrupt(model, optimizer, cache, batch, *rest, **kw):
            if batch is plan[3]:
                raise RuntimeError("synthetic interruption")
            return real_step(model, optimizer, cache, batch, *rest, **kw)

        with mock.patch.object(train, "train_step", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                train.train_stage(args, ctx, "joint", "D")
        latest = load(branch / "latest.pt")
        self.assertEqual(latest["step"], 3)
        self.assertTrue(latest["optimizer"]["state"])
        self.assertFalse((branch / "final.pt").exists())
        incompatible = SimpleNamespace(**{**vars(args), "max_frames": 401})
        with self.assertRaisesRegex(ValueError, "incompatible resume"):
            train.train_stage(incompatible, ctx, "joint", "D")
        train.train_stage(args, ctx, "joint", "D")
        recovered = load(branch / "final.pt")
        self.assertEqual(recovered["val"], full["val"])
        for key, value in full["model"].items():
            self.assertTrue(torch.equal(value, recovered["model"][key]), key)
        self.assertEqual((run / "joint/D/val_scores.csv").read_bytes(),
                         (branch / "val_scores.csv").read_bytes())
        logs = [json.loads(line) for line in (branch / "events.jsonl").read_text().splitlines()]
        self.assertEqual([r["step"] for r in logs if r["event"] == "start"], [2, 3])
        self.assertEqual([r["step"] for r in logs if r["event"] == "val"], [4, 5, 6, 7])
        self.assertEqual(logs[-1]["event"], "done")
        self.assertLess(logs[-2]["diagnostics"]["max_root_residual"], 1e-5)
        self.assertFalse(list(root.rglob("test_scores.csv")))
        with mock.patch.object(train, "train_step", side_effect=AssertionError):
            train.train_stage(args, ctx, "joint", "D")


if __name__ == "__main__":
    unittest.main(verbosity=2)
