"""计分函数的手算核对。运行 python -B -m unittest test_bench"""
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bench


def slow_ndcg(ranked, relevant, k=10):
    """按定义逐位累加，和 bench.measures 的写法互相独立。"""
    gain = [1 if key in relevant else 0 for key in ranked[:k]]
    best = sorted([1] * len(relevant) + [0] * k, reverse=True)[:k]
    total = ideal = 0.0
    for place in range(1, k + 1):
        discount = math.log(place + 1, 2)
        total += (gain[place - 1] if place <= len(gain) else 0) / discount
        ideal += best[place - 1] / discount
    return total / ideal


class Scoring(unittest.TestCase):
    def test_hand_computed(self):
        ndcg, recall, mrr, hit = bench.measures(["x", "a", "b"], {"a", "b"})
        self.assertAlmostEqual(ndcg, (1 / math.log2(3) + 1 / 2) / (1 + 1 / math.log2(3)))
        self.assertAlmostEqual(ndcg, 0.6934, places=4)
        self.assertEqual((recall, mrr, hit), (1.0, 0.5, 1.0))

    def test_edges(self):
        self.assertEqual(bench.measures([], {"a"}), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(bench.measures(["a"], {"a"})[0], 1.0)
        self.assertEqual(bench.measures(list("uvwxya"), {"a"})[3], 0.0)
        many = {str(i) for i in range(31)}
        self.assertAlmostEqual(bench.measures([str(i) for i in range(10)], many)[0], 1.0)

    def test_matches_independent_formula(self):
        rng = random.Random(1)
        for _ in range(2000):
            pool = [str(i) for i in range(40)]
            relevant = set(rng.sample(pool, rng.randint(1, 31)))
            ranked = rng.sample(pool, rng.randint(0, 10))
            self.assertAlmostEqual(bench.measures(ranked, relevant)[0], slow_ndcg(ranked, relevant), places=12)

    def test_missing_query_scores_zero(self):
        relevant = {"q1": {"a"}, "q2": {"b"}}
        report = bench.evaluate(relevant, {"dense": {"q1": ["a"]}})
        self.assertEqual(report["systems"]["dense"]["ndcg@10"], 50.0)
        self.assertEqual(report["systems"]["dense"]["empty"], 1)

    def test_run_file_is_validated(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.trec"
            path.write_text("q1 Q0 a 1 10 dense\nq1 Q0 b 2 9 dense\n")
            self.assertEqual(bench.load_run(path, {"q1"})["q1"], ["a", "b"])
            for bad in ("q1 Q0 a 2 9 dense\n", "q9 Q0 a 1 10 dense\n", "q1 Q0 a 1 10 dense\nq1 Q0 a 2 9 dense\n"):
                path.write_text(bad)
                with self.assertRaises(SystemExit):
                    bench.load_run(path, {"q1"})

    def test_bootstrap_is_repeatable(self):
        relevant = {str(i): {"a"} for i in range(50)}
        run = {str(i): ["a"] if i % 3 else ["b", "a"] for i in range(50)}
        self.assertEqual(bench.evaluate(relevant, {"dense": run}), bench.evaluate(relevant, {"dense": run}))
        self.assertTrue(np.isfinite(bench.evaluate(relevant, {"dense": run})["systems"]["dense"]["ndcg@10_ci95"]).all())


if __name__ == "__main__":
    unittest.main()
