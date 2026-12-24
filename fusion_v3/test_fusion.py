"""运行 PYTHONHASHSEED=0 python -B -m unittest test_fusion"""

from heapq import nsmallest
import json
from statistics import median
import sys
from timeit import Timer
import unittest

import tune

v3, v2 = tune.v3, tune.load("fusion_v2")
HAS_TABLE = (tune.DATA / "fusion" / "t2.npz").exists() and (tune.DATA / "t2retrieval" / "corpus.jsonl").exists()


def order(result, k=10):
    return nsmallest(k, result, key=lambda key: (-result[key][1], result[key][0]))


class Words(unittest.TestCase):
    def test_units(self):
        self.assertEqual(v3.units("光栅尺怎么清洗"), ["光栅", "栅尺", "清洗"])
        self.assertEqual(v3.units("ＦＡＮＵＣ 0i-MD 的 I32.2 是什么"), ["fanuc", "0i-md", "的", "i32.2"])
        self.assertEqual(v3.units("为什么"), ["为什", "什么"])
        self.assertEqual(v3.units("？！"), [])

    def test_whole_identifiers_only(self):
        self.assertTrue(v3.appears("g5", "执行 g5 指令"))
        self.assertTrue(v3.appears("g5", "g54 与g5指令"))
        self.assertFalse(v3.appears("g5", "执行 g54 指令"))
        self.assertFalse(v3.appears("g5", "ag5"))
        self.assertTrue(v3.appears("主轴", "加工中心主轴箱"))

    def test_rare_words_weigh_more(self):
        texts = ["主轴 噪声", "主轴", "主轴", "噪声"]
        full, common, _, rare = v3.coverage(["主轴", "噪声"], texts)
        self.assertAlmostEqual(full, 1.0)
        self.assertGreater(rare, common)
        self.assertLess(max(v3.coverage(["主轴", "没有"], texts)), 1.0)
        self.assertEqual(v3.coverage([], texts), [0.0] * 4)


class Fusion(unittest.TestCase):
    lexical = {"a": (8, 20.0), "b": (5, 12.0), "z": (9, 0.0)}
    dense = {"c": (1, 0.8), "a": (2, 0.6), "b": (3, 0.5)}
    texts = {"a": "无关内容", "b": "主轴箱噪声的处理", "c": "主轴", "z": ""}

    def text(self, key, row):
        return self.texts[key]

    def test_without_text_matches_v2_formula(self):
        mine = v3.fuse(self.lexical, self.dense, "主轴噪声", bm25=0.009)
        theirs = v2.fuse(self.lexical, self.dense, "主轴噪声")
        self.assertEqual(mine.keys(), theirs.keys())
        for key in mine:
            self.assertEqual(mine[key][0], theirs[key][0])
            self.assertAlmostEqual(mine[key][1], theirs[key][1], places=15)

    def test_empty_and_single_channel(self):
        self.assertEqual(v3.fuse({}, {}, "主轴", self.text), {})
        self.assertEqual(order(v3.fuse(self.lexical, {}, "主轴"))[0], "a")
        # 有原文可核对时，真正含有这个词的记录排前面。
        self.assertEqual(order(v3.fuse(self.lexical, {}, "主轴", self.text))[0], "b")
        self.assertEqual(order(v3.fuse({}, self.dense, "主轴", self.text))[0], "c")
        self.assertEqual(v3.fuse({"z": (9, 0.0)}, {}, "？")["z"], (9, 0.0))

    def test_wording_can_change_the_order_and_inputs_stay_intact(self):
        dense = {"a": (2, 0.50), "b": (3, 0.49)}
        before = dict(dense)
        self.assertEqual(order(v3.fuse({}, dense, "主轴箱噪声"))[0], "a")
        self.assertEqual(order(v3.fuse({}, dense, "主轴箱噪声", self.text))[0], "b")
        self.assertEqual(dense, before)
        runs = [v3.fuse(self.lexical, self.dense, "主轴噪声", self.text) for _ in range(2)]
        self.assertEqual(list(runs[0].items()), list(runs[1].items()))

    def test_best_possible_score_is_two_votes(self):
        result = v3.fuse({"b": (3, 9.0)}, {"b": (3, 0.7)}, "主轴箱噪声", self.text)
        self.assertAlmostEqual(result["b"][1], 2 / 61)

    def test_confident_vectors_ignore_keywords(self):
        dense = {"a": (1, 1.0), "b": (2, 0.99)}
        self.assertEqual(order(v3.fuse({"b": (2, 50.0)}, dense, "主轴箱噪声", self.text))[0], "a")


class Frozen(unittest.TestCase):
    def test_archive_matches_defaults(self):
        archive = json.loads((tune.HERE / "candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(tune.GRID[archive["winner"]], (v3.BM25, v3.COVER))
        self.assertTrue(archive["adopt"] and archive["candidates"][archive["winner"]]["passed"])
        self.assertTrue(set(tune.GRID) | {"equal", "dense", "v1", "v2"} >= set(archive["candidates"]))
        best = max((r["ndcg@10"], n) for n, r in archive["candidates"].items() if n in tune.GRID and r["passed"])
        self.assertEqual(best[1], archive["winner"])

    def test_recorded_cnc_result(self):
        self.assertTrue(tune.passes(json.loads((tune.HERE / "cnc.json").read_text(encoding="utf-8"))["after"]))

    @unittest.skipUnless(HAS_TABLE, "需要候选表和 T2 原文，公开仓库里没有")
    def test_table_scoring_matches_the_real_function(self):
        data = tune.table()
        name = json.loads((tune.HERE / "candidates.json").read_text(encoding="utf-8"))["winner"]
        w, c = tune.GRID[name]
        for i in range(0, 11406, 571):
            span = slice(data["offsets"][i], data["offsets"][i + 1])
            rows, places = data["row"][span], data["bm25_rank"][span]
            lexical = {int(r): (int(r), float(s)) for p, r, s in
                       sorted(zip(places.tolist(), rows.tolist(), data["bm25_score"][span].tolist())) if p}
            dense = {int(r): (int(r), float(s)) for _, r, s in
                     sorted(zip(data["dense_rank"][span].tolist(), rows.tolist(), data["dense_score"][span].tolist()))}
            real = v3.fuse(lexical, dense, data["queries"][i], lambda key, row: data["texts"][row])
            tune.STATE.update(data)
            label = dict(zip(rows.tolist(), data["label"][span].tolist()))
            ideal = tune.DISCOUNT[:min(10, data["relevant"][i])].sum()
            expected = sum(d for d, key in zip(tune.DISCOUNT, order(real)) if label[key]) / ideal
            self.assertAlmostEqual(tune.question(i)[f"w{w:g}_c{c:g}"], expected, places=12)

    def test_speed(self):
        try:
            from industrial_rag.retrieval.hybrid import _fuse
        except ImportError:
            self.skipTest("需要项目源码")
        n = 100_000
        lexical = {f"p{i * 7 % n}": (i * 7 % n, 40 - i / n) for i in range(n)}
        dense = {f"p{i * 11 % n}": (i * 11 % n, 0.7 - i / n / 2) for i in range(n)}
        words = "主轴箱在变档之后出现异常噪声" * 30
        cost = [median(Timer(f).repeat(7, 1)) for f in
                (lambda: _fuse(lexical, dense), lambda: v3.fuse(lexical, dense, "变档后主轴箱噪声", lambda k, r: words))]
        print(f"\n两路各 10 万条：现有融合 {1000 * cost[0]:.1f} ms，v3 {1000 * cost[1]:.1f} ms", file=sys.stderr)
        self.assertLess(cost[1], 1.5 * cost[0])


if __name__ == "__main__":
    unittest.main()
