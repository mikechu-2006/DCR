"""CPU checks for exact raw-window resets and the validation-only probe."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_history_memory_probe as probe  # noqa: E402
from dcr.cnn_history_eval import EvalSet  # noqa: E402
from dcr.cnn_history_train import predict  # noqa: E402


class SmallCache:
    frames = {1: 281, 2: 385, 3: 407}

    def __init__(self, directory):
        self.directory = directory
        (directory / "index.json").write_text("{}")
        generator = torch.Generator().manual_seed(412)
        self.x = torch.randn(3, 20, 420, generator=generator)
        self.hist = torch.randint(0, 2, (3, 12, 420), generator=generator).float()

    def batch(self, ids):
        idx = [i - 1 for i in ids]
        lengths = torch.tensor([self.frames[i] for i in ids])
        width = ((int(lengths.max()) + 19) // 20) * 20
        valid = torch.arange(width) < lengths[:, None]
        return (self.x[idx, :, :width] * valid[:, None],
                self.hist[idx, :, :width] * valid[:, None], valid[:, ::2].float(), lengths)


class MemoryProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_exact_windows_and_entry_timing(self):
        lengths = torch.tensor([281, 385, 407])
        hist = torch.randn(3, 12, 420, generator=torch.Generator().manual_seed(3))
        for arm in "BCDE":
            history = probe.CNNHistory(arm, query_chunk=4).history
            full = history.memory(hist, lengths)
            for width in (1, 13):
                m = probe.recent(history, hist, lengths, full, width, 5)
                for i, length in enumerate(lengths.tolist()):
                    for b in range(1, (length + 19) // 20):
                        raw = hist[i:i + 1, :, 20 * max(0, b - width):20 * b]
                        raw = F.pad(raw, (0, 20))
                        direct = history.memory(raw, torch.tensor([raw.size(2)]))
                        torch.testing.assert_close(m[i, b], direct[0, -1], atol=1e-6, rtol=1e-5)
                    self.assertFalse(m[i, (length + 19) // 20:].count_nonzero())

    def test_archived_validation_and_cpu_comparison(self):
        val = EvalSet(pd.DataFrame(dict(
            split=["val"] * 3, player_id=[1] * 3, player_id_base=[1] * 3,
            beatmap_id=[1, 2, 3], loss=[0.05, 0.04, 0.07])), "val")
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as root:
            cache = SmallCache(Path(root))
            path = cache.directory / "joint/C"
            path.mkdir(parents=True)
            model = probe.CNNHistory("C")
            with torch.no_grad():
                model.history.gate.weight.fill_(0.5)
            scores, _ = predict(model, cache, val, device, 850, path / "val_scores.csv")
            cfg = dict(seed=0, stage="joint", arm="C", stop=3, max_frames=850, query_chunk=256,
                       precision="fp32", cache_sha256=probe.digest(cache.directory / "index.json"))
            checkpoint = dict(model=model.state_dict(), config=cfg, step=3, val=val.evaluate(scores))
            torch.save(checkpoint, path / "final.pt")
            result = probe.run_branch(path, cache, val, device, 8)
            json.dumps(result, allow_nan=False)
            self.assertLess(result["archive_max_abs_error"], 1e-7)
            self.assertGreater(result["diagnostics"]["gru_carry_z"]["mean"], 0)
            self.assertGreater(result["diagnostics"]["s_abs"]["mean"], 0)
            self.assertEqual(set(result["metrics"]),
                             {"original", "zero", "delay13", "recent1", "recent13", "other_chart"})
            self.assertEqual(result["metrics"]["original"]["delta_nll_fixed"], 0)
            for row in result["metrics"].values():
                self.assertGreater(row["beta_refit"], 0)
                self.assertLessEqual(row["nll_refit"], row["nll_fixed"] + 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
