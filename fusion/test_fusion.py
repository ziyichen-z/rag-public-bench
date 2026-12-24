"""自造数据单测，以及 T2 可见半集抽样和冻结结果的离线复核。"""

import json
import math
import unittest

import numpy as np

from fusion import DEFAULT, EQUAL, GUARDS, Rule, fuse, has_identifier
from tune import Batch, CANDIDATES, CNC, CNC_BEFORE, DATA, HERE, METRICS, compare, load_visible, report


def ordered(result):
    return sorted(result, key=lambda key: (-result[key][1], result[key][0]))


class FusionTests(unittest.TestCase):
    def test_empty_and_single_channel(self):
        for rule in CANDIDATES.values():
            self.assertEqual(fuse({}, {}, "", rule=rule), {})
            for lexical, dense in (({"x": (3, 0)}, {}), ({}, {"x": (3, -0.2)})):
                result = fuse(lexical, dense, "", rule=rule)
                self.assertEqual(result["x"][0], 3)
                self.assertGreater(result["x"][1], 0)

    def test_union_zero_bm25_and_determinism(self):
        lexical = {"a": (8, 4), "b": (5, 0)}
        dense = {"c": (1, 0.8), "a": (2, 0.6)}
        original = lexical.copy(), dense.copy()
        result = fuse(lexical, dense, "报警", rule=EQUAL)
        self.assertEqual(result, {"a": (8, 1/61 + 1/62), "b": (5, 1/62), "c": (1, 1/61)})
        for rule in CANDIDATES.values():
            first = fuse(lexical, dense, "查询", rule=rule)
            self.assertEqual(list(first.items()), list(fuse(lexical, dense, "查询", rule=rule).items()))
        self.assertEqual((lexical, dense), original)

    def test_contribution_and_row_ties(self):
        for x, y in ((1, 7), (7, 1)):
            for rule in CANDIDATES.values():
                row, score = fuse({"a": (x, 9)}, {"a": (y, 0.2)}, "查询", rule=rule)["a"]
                self.assertAlmostEqual(score, 2 / 61)
                self.assertEqual(row, min(x, y) if rule == EQUAL else y)
        lexical = {"a": (9, 4), "b": (2, 3)}
        dense = {"b": (3, 0.7), "a": (1, 0.5)}
        tied = fuse(lexical, dense, "", rule=EQUAL)
        self.assertEqual(ordered(tied), ["b", "a"])
        self.assertEqual(tied["a"][0], 9)
        self.assertEqual(fuse(lexical, dense, "", rule=Rule(0.1))["a"][0], 1)
        self.assertEqual(fuse(lexical, dense, "", rule=Rule(0.2, 1800))["a"][0], 9)

    def test_protection_and_gap(self):
        lexical = {"a": (3, 1)}
        dense = {"b": (4, 0.75), "a": (8, 0.25)}
        rule = Rule(0.1, 600, "id")
        for query in ("错误７２", "查 Z_En", "AX 是否有效"):
            self.assertEqual(fuse(lexical, dense, query, rule=rule), fuse(lexical, dense, query, rule=EQUAL))
        plain = fuse(lexical, dense, "什么原因", rule=rule)
        self.assertAlmostEqual(plain["a"][1], 0.2/61 + 1.8/362)
        self.assertEqual(ordered(plain), ["b", "a"])

    def test_frozen_default(self):
        self.assertEqual(DEFAULT, Rule(0.15, 300, "code"))
        lexical = {"a": (3, 1)}
        dense = {"b": (4, 0.75), "a": (8, 0.25)}
        for query in ("普通问题", "２０２６年", "第3次", "小写型号 a7"):
            result = fuse(lexical, dense, query)
            self.assertAlmostEqual(result["a"][1], 0.3 / 61 + 1.7 / 212)
            self.assertEqual(ordered(result), ["b", "a"])
        for query in ("Ｘ２", "RUN_OK", "m8.2", "查 #72", "0x3a", "1234", "报警 1034 怎么办"):
            self.assertEqual(fuse(lexical, dense, query), fuse(lexical, dense, query, rule=EQUAL))
        self.assertTrue(has_identifier("第3次", "id"))
        self.assertFalse(has_identifier("第3次", "mixed"))
        self.assertTrue(has_identifier("小写型号 a7", "mixed"))


def sample():
    """先生成完整排名，再打乱两路前 200 并集的行序。"""
    rng = np.random.default_rng(137)
    examples, offsets, relevant = [], [0], []
    arrays = {k: [] for k in ("row", "dense_rank", "dense_score", "bm25_rank", "label")}
    for i, n in enumerate([0, 1, 8, 13, 202, 405, 717, 1100] * 3):
        query = ("普通问题", "参数 A3", "信号 RUN_OK", "日常用法", "设备 Ｘ２")[i % 5]
        cosine = rng.integers(-100, 801, n).astype(np.float32) / 1000
        bm = rng.integers(-3, 20, n)
        if i % 7 == 0:
            bm[:] = -1
        labels = rng.random(n) < 0.19
        relevant.append(int(labels.sum()) + i % 3)
        dr, br = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        dense, lexical = {}, {}
        for j in np.argsort(-cosine, stable=True):
            dense[int(j)] = int(j), float(cosine[j])
            dr[j] = len(dense)
        for j in np.argsort(-bm, stable=True):
            if bm[j] >= 0:
                lexical[int(j)] = int(j), float(bm[j])
                br[j] = len(lexical)
        rows = rng.permutation(np.flatnonzero((dr <= 200) | ((br > 0) & (br <= 200))))
        offsets.append(offsets[-1] + len(rows))
        for key, values in zip(arrays, (rows, dr[rows], cosine[rows], br[rows], labels[rows]), strict=True):
            arrays[key].append(values)
        examples.append((query, lexical, dense, labels))
    table = {k: np.concatenate(v) for k, v in arrays.items()}
    table.update(offsets=np.array(offsets), relevant=np.array(relevant))
    return table, examples


class TuningTests(unittest.TestCase):
    def test_top10_and_ndcg_against_scalar(self):
        table, examples = sample()
        queries = [x[0] for x in examples]
        batch = Batch(table, queries, 0, len(queries))
        scores = compare(table, queries, batch_size=5)
        discount = [1 / math.log2(i + 2) for i in range(10)]
        for name, rule in CANDIDATES.items():
            top = np.take_along_axis(batch.row, batch.top10(rule), axis=1)
            total = 0.0
            for i, (query, lexical, dense, labels) in enumerate(examples):
                expected = ordered(fuse(lexical, dense, query, rule=rule))[:10]
                self.assertEqual(top[i][top[i] >= 0].tolist(), expected, (name, i))
                ideal = sum(discount[:table["relevant"][i]])
                if ideal:
                    total += sum(d for j, d in zip(expected, discount) if labels[j]) / ideal
            self.assertAlmostEqual(scores[name], 100 * total / len(examples), places=12)

    def test_vector_tie_and_ideal_outside_candidates(self):
        table = dict(offsets=np.array([0, 2]), row=[8, 3], dense_rank=[1, 2],
                     dense_score=[0.7, 0.6], bm25_rank=[2, 1], label=[0, 1], relevant=np.array([5]))
        scores = compare(table, ["查找"])
        ideal = sum(1 / math.log2(i) for i in range(2, 7))
        self.assertAlmostEqual(scores["equal"], 100 / ideal)
        self.assertAlmostEqual(scores["dense"], 100 / math.log2(3) / ideal)

    def test_gates_ties_and_selection_below_dense(self):
        before = (8, 7, 3)
        checks = dict.fromkeys(CANDIDATES, before)
        scores = dict.fromkeys(CANDIDATES, 70.0)
        for name, counts in zip(("id_w0.025", "id_w0.05", "id_w0.1"), ((7, 7, 3), (8, 6, 3), (8, 7, 2))):
            checks[name] = counts
            scores[name] = 99
        scores.update({"w0.1_g600": 81.0, "w0.05": 80.99, "w0.1": 80.95, "w0.2": 80.9})
        result = report(scores, before, checks)
        self.assertEqual(set(result["candidates"]), set(CANDIDATES))
        self.assertEqual(result["protocol_winner"], "w0.1")
        self.assertNotIn("w0.2", result["tied"])  # 恰差 0.1 分不并列
        self.assertEqual(len(result["eligible"]), len(CANDIDATES) - 3)
        scores["dense"] = 85.0
        checks["dense"] = (7, 6, 3)
        result = report(scores, before, checks)
        self.assertEqual(result["recommendation"], "w0.1")
        self.assertLess(result["delta_vs_dense"], 0)

    def test_archive_includes_rejected_controls(self):
        self.assertEqual(CNC.keys(), CANDIDATES.keys())
        self.assertEqual(CNC["equal"], CNC_BEFORE)
        scores = dict.fromkeys(CANDIDATES, 70.0)
        scores["dense"] = 85.0
        result = report(scores, CNC_BEFORE, CNC)
        for name, rule in CANDIDATES.items():
            record = result["candidates"][name]
            self.assertEqual(record["ndcg@10"], scores[name])
            self.assertEqual(record["params"], dict(bm25=rule.bm25, gap=rule.gap))
            self.assertEqual(tuple(record["cnc"].values()), CNC[name])
            self.assertEqual(name in result["eligible"], record["passed"])
        self.assertEqual(result["protocol_winner"], "equal")


def restore_ranking(rows, ranks, scores):
    """用负键占据并集外的名次，避免把第 5000 名等误算为第 201 名。"""
    present = {int(rank): (int(row), (int(row), float(score)))
               for row, rank, score in zip(rows, ranks, scores, strict=True) if rank > 0}
    return dict(present.get(i, (-i, (-1, 0.0))) for i in range(1, max(present, default=0) + 1))


class ResultTests(unittest.TestCase):
    @unittest.skipUnless((DATA / "t2.npz").exists(), "需要候选表，公开仓库里没有")
    def test_visible_top10(self):
        table, queries = load_visible()
        self.assertEqual(len(queries), 11406)
        # 三个保护范围逐层收窄，每层和无标识符组各抽两题。
        levels = np.array([sum(has_identifier(q, g) for g in GUARDS) for q in queries])
        rng = np.random.default_rng(20261223)
        for level in range(len(GUARDS) + 1):
            for i in rng.choice(np.flatnonzero(levels == level), 2, replace=False):
                span = slice(*table["offsets"][i:i + 2])
                rows = table["row"][span].tolist()
                lexical = restore_ranking(rows, table["bm25_rank"][span], table["bm25_score"][span])
                dense = restore_ranking(rows, table["dense_rank"][span], table["dense_score"][span])
                batch = Batch(table, queries, i, i + 1)
                for name, rule in CANDIDATES.items():
                    kwargs = {} if rule == DEFAULT else {"rule": rule}
                    result = fuse(lexical, dense, queries[i], **kwargs)
                    expected = sorted(rows, key=lambda row: (-result[row][1], row))[:10]
                    actual = batch.row[0, batch.top10(rule)[0]].tolist()
                    self.assertEqual(actual, expected, (name, i))

    def test_frozen_archives(self):
        archive = json.loads((HERE / "candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(archive["queries"], 11406)
        self.assertEqual(len(archive["candidates"]), 30)
        scores = {k: v["ndcg@10"] for k, v in archive["candidates"].items()}
        self.assertEqual(archive, dict(report(scores, CNC_BEFORE, CNC), queries=11406))
        winner = archive["protocol_winner"]
        self.assertEqual(CANDIDATES[winner], DEFAULT)
        check = json.loads((HERE / "cnc.json").read_text(encoding="utf-8"))
        self.assertTrue(check["passed"])
        self.assertEqual(tuple(check["before"][key] for key in METRICS), CNC_BEFORE)
        self.assertEqual(tuple(check["after"][key] for key in METRICS), CNC[winner])


if __name__ == "__main__":
    unittest.main()
