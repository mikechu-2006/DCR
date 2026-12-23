"""Check the standalone page using only observed SV35 summaries."""
import json
import unittest

from scripts import cnn_sv35_view as view


class TestSV35View(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        analysis = view.RUN / "analysis"
        cls.preview = not (analysis / "summary.json").is_file()
        if cls.preview and not (analysis / "references/summary.json").is_file():
            raise unittest.SkipTest("Run scripts/cnn_sv35_length.py --arms first")
        cls.data = view.aggregate(references_only=cls.preview)

    def test_partitions_and_sunny_steps(self):
        for mode, pairs in (("full", 788061), ("dan", 288509)):
            rows = self.data[mode]["rows"]
            self.assertEqual(len(rows), 7)
            self.assertEqual(sum(r["pairs"] for r in rows[:6]), pairs)
            self.assertEqual(rows[6]["pairs"], pairs)
            for r in rows:
                old, kept, reweighted, matched, current, removed = r["sunny"]
                self.assertEqual(old["pairs"], kept["pairs"] + removed["pairs"])
                for step in (kept, reweighted, matched, current):
                    self.assertEqual(step["pairs"], r["pairs"])
                for model in view.REFERENCES:
                    self.assertAlmostEqual(current[model], r["nll"][model])

    def test_swap_reverses_intervals_and_seeds(self):
        for mode in ("full", "dan"):
            for row in self.data[mode]["rows"]:
                for key, gap in row["gaps"].items():
                    a, b = key.split("-")
                    other = row["gaps"][f"{b}-{a}"]
                    self.assertAlmostEqual(gap["delta"], row["nll"][a] - row["nll"][b])
                    self.assertAlmostEqual(gap["delta"], -other["delta"])
                    for metric in ("ci", "loo"):
                        self.assertEqual(gap[metric], [-x for x in reversed(other[metric])])
                    expected = 3 if a in view.ARMS or b in view.ARMS else 0
                    self.assertEqual(len(gap["seeds"]), expected)
                    self.assertEqual(gap["seeds"], [-x for x in other["seeds"]])

    def test_self_contained_and_full_default(self):
        html = view.render(references_only=self.preview)
        self.assertNotIn("__DCR_SUMMARY__", html)
        self.assertNotIn("http", html.replace("http-equiv", ""))
        self.assertNotIn("beatmap_id", html)
        self.assertNotIn("player_id", html)
        self.assertLess(html.index('value="full"'), html.index('value="dan"'))
        payload = html.split("const data=", 1)[1].split(";\n", 1)[0]
        self.assertEqual(json.loads(payload), self.data)


if __name__ == "__main__":
    unittest.main()
