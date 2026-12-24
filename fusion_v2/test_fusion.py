"""单元测试、逐题排序交叉核对、协议及冻结档复核。"""

from importlib.util import find_spec
import json
import math
from statistics import median
import tempfile
from timeit import Timer
import unittest

import numpy as np

from fusion import DEFAULT, K, Rule, fuse
import tune

needs_table = unittest.skipUnless((tune.DATA / "t2.npz").exists(), "需要候选表，公开仓库里没有")


def ordered(result, keys=None):
    return sorted(result if keys is None else keys, key=lambda k: (-result[k][1], result[k][0]))


class FusionTests(unittest.TestCase):
    def test_empty_and_one_channel(self):
        self.assertEqual(fuse({}, {}, ""), {})
        for lexical, dense in [
            ({"a": (6, 7.0), "b": (2, 2.0), "z": (9, 0.0)}, {}),
            ({}, {"a": (6, 0.91), "b": (2, 0.0), "z": (9, -0.5)}),
        ]:
            result = fuse(lexical, dense, "只有一路")
            self.assertEqual(ordered(result), ["a", "b", "z"])
            self.assertEqual([result[k][0] for k in result], [6, 2, 9])
            self.assertTrue(all(math.isfinite(s) for _, s in result.values()))

    def test_zero_bm25_union_and_determinism(self):
        lexical = {"a": (8, 5.0), "b": (5, 0.0), "c": (1, 0.0)}
        dense = {"d": (2, 0.9), "b": (9, 0.5), "a": (7, 0.3)}
        original = lexical.copy(), dense.copy()
        result = fuse(lexical, dense, "信号")
        self.assertEqual(result.keys(), lexical.keys() | dense.keys())
        self.assertEqual(result["c"], (1, 0.0))
        self.assertEqual(result["b"][0], 9)
        for q in ("信号", "小写 a3", "大写 AC", "Ｘ２", "0x12", ""):
            self.assertEqual(list(fuse(lexical, dense, q).items()), list(result.items()))
        self.assertEqual((lexical, dense), original)
        zeros = {"b": (3, 0.0), "a": (6, 0.0)}
        self.assertEqual(fuse(zeros, {}, ""), zeros)
        self.assertEqual(fuse(zeros, dense, ""), fuse({}, dense, ""))

    def test_contributions_and_row_ties(self):
        # 固定同一对峰值，分别给出两路相等、词法较大和向量较大的贡献。
        lexical = {"a": (8, 2.0), "b": (7, 1.0), "c": (4, 1.0), "d": (9, 0.5)}
        dense = {"d": (6, 0.75), "c": (5, 0.0), "b": (1, 0.0), "a": (2, -0.5)}
        result = fuse(lexical, dense, "", rule=Rule("raw", 1.0))
        self.assertEqual([result[k][0] for k in "abcd"], [8, 1, 4, 6])
        self.assertEqual(result["b"][1], result["c"][1])
        self.assertEqual(ordered(result), ["a", "d", "b", "c"])
        self.assertAlmostEqual(result["a"][1], 2 / 61 * 2.5 / 3.75)
        # 默认公式对同分项也要选择较小行号。
        for x, y in ((3, 8), (8, 3)):
            self.assertEqual(fuse({"p": (x, 0)}, {"p": (y, -1.0)}, "")["p"], (min(x, y), 0.0))

    def test_scale_and_sensitivity(self):
        lexical = {"p": (8, 40.0), "q": (2, 10.0)}
        dense = {"p": (1, 0.8), "q": (3, 0.6)}
        base = fuse(lexical, dense, "")
        self.assertAlmostEqual(base["p"][1], 2 / (K + 1), places=15)
        self.assertGreater(fuse(dict(lexical, q=(2, 20.0)), dense, "")["q"][1], base["q"][1])
        self.assertGreater(fuse(lexical, dict(dense, q=(3, 0.7)), "")["q"][1], base["q"][1])
        self.assertLess(base["p"][1], base["q"][1] + 1 / 61)

    def test_frozen_votes_and_rows(self):
        self.assertEqual(DEFAULT, Rule("margin", 0.009))
        lexical = {"a": (8, 125.0), "b": (7, 10.0)}
        dense = {"b": (4, 0.0), "a": (3, -0.5)}
        result = fuse(lexical, dense, "A7")
        scale = (2 / 61) / (1 + 0.009 * 125)
        self.assertEqual(result["a"][0], 8)
        self.assertEqual(result["b"][0], 4)
        self.assertAlmostEqual(result["a"][1], scale * (0.009 * 125 + 0.5))
        self.assertAlmostEqual(result["b"][1], scale * (0.009 * 10 + 1))
        for x, y in ((3, 8), (8, 3)):
            tied = fuse({"p": (x, 1 / 0.009)}, {"p": (y, 0.0)}, "")
            self.assertEqual(tied["p"][0], min(x, y))
            self.assertAlmostEqual(tied["p"][1], 2 / 61)


def synthetic():
    """含空路、异路缺席、跳号、零分和原分并列的乱序并集。"""
    rng = np.random.default_rng(137)
    columns = {k: [] for k in ("row", "bm25_rank", "bm25_score", "dense_rank", "dense_score", "label")}
    examples, offsets, relevant = [], [0], []
    for i, n in enumerate((0, 1, 7, 12, 24, 65, 218, 550, 850, 900)):
        query = ("主轴", "参数 A3", "类型 23", "X_Y", "原因")[i % 5]
        labels = rng.random(n) < 0.16
        relevant.append(int(labels.sum()) + i % 3)
        bm = rng.integers(-5, 20, n).astype(float)
        cos = rng.integers(-20, 21, n) / 20
        if i == 2:
            bm[:] = -1
        if i == 5:
            bm[:] = 0
        present = rng.random(n) > 0.1
        if i == 3:
            present[:] = False
        br, dr = np.zeros(n, int), np.zeros(n, int)
        lexical, dense = {}, {}
        for j in np.argsort(-bm, kind="stable"):
            if bm[j] >= 0:
                lexical[int(j)] = int(j), float(bm[j])
                br[j] = len(lexical)
        for j in np.argsort(-cos, kind="stable"):
            if present[j]:
                dense[int(j)] = int(j), float(cos[j])
                dr[j] = len(dense)
        rows = rng.permutation(np.flatnonzero(((br > 0) & (br <= 200)) | ((dr > 0) & (dr <= 200))))
        offsets.append(offsets[-1] + len(rows))
        for key, a in zip(columns, (rows, br[rows], bm[rows], dr[rows], cos[rows], labels[rows]), strict=True):
            columns[key].append(a)
        examples.append((query, lexical, dense, labels))
    table = {k: np.concatenate(v) for k, v in columns.items()}
    table.update(offsets=np.array(offsets), relevant=np.array(relevant))
    return table, examples


def restore_ranking(rows, ranks, values):
    """在并集外的名次插入负键占位，保留真实名次和查询峰值。"""
    present = {int(r): (int(row), (int(row), float(s)))
               for row, r, s in zip(rows, ranks, values, strict=True) if r}
    result = {}
    prev = 0.0
    for i in range(1, max(present, default=0) + 1):
        key, pair = present.get(i, (-i, (-1, prev)))
        result[key] = pair
        prev = pair[1]
    return result


class EvaluationTests(unittest.TestCase):
    def check_top10(self, batch, i, name, query, lexical, dense):
        method, params = tune.CANDIDATES[name]
        chosen = method == DEFAULT.method and Rule(method, **params) == DEFAULT
        fn = fuse if chosen else tune.scalar(name)
        result = fn(lexical, dense, query)
        rows = batch.row[i, batch.valid[i]].tolist()
        expected = ordered(result, rows)[:10]
        actual = batch.row[i, batch.top10(name)[i]]
        self.assertEqual(actual[actual >= 0].tolist(), expected, (name, i))
        return expected

    def test_synthetic_top10_and_ndcg(self):
        table, examples = synthetic()
        queries = [q for q, *_ in examples]
        batch = tune.Batch(table, queries, 0, len(queries))
        scores = tune.compare(table, queries, batch_size=3)
        discount = [1 / math.log2(k + 2) for k in range(10)]
        for name in tune.CANDIDATES:
            total = 0.0
            for i, (q, lexical, dense, labels) in enumerate(examples):
                top = self.check_top10(batch, i, name, q, lexical, dense)
                ideal = sum(discount[:table["relevant"][i]])
                if ideal:
                    total += sum(d for d, j in zip(discount, top) if labels[j]) / ideal
            self.assertAlmostEqual(scores[name], total * 100 / len(queries), places=12)

    @needs_table
    def test_visible_top10(self):
        table, queries = tune.load_visible()
        rng = np.random.default_rng(20261223)
        protected = np.array([tune.v1.has_identifier(q, "code") for q in queries])
        for group, count in ((protected, 2), (~protected, 8)):
            for i in rng.choice(np.flatnonzero(group), count, replace=False):
                span = slice(*table["offsets"][i:i + 2])
                rows = table["row"][span]
                lexical, dense = [restore_ranking(rows, table[p + "_rank"][span], table[p + "_score"][span])
                                  for p in ("bm25", "dense")]
                batch = tune.Batch(table, queries, i, i + 1)
                for name in tune.CANDIDATES:
                    self.check_top10(batch, 0, name, queries[i], lexical, dense)


class ProtocolTests(unittest.TestCase):
    def test_five_gates(self):
        scores = dict.fromkeys(tune.CANDIDATES, 85.0)
        checks = {k: tune.BEFORE.copy() for k in scores}
        names = list(scores)[3:8]
        for name, key in zip(names, tune.METRICS, strict=True):
            checks[name][key] += {"extra_kept": 1, "mrr": -0.0001}.get(key, -1)
            scores[name] = 95.0
        result = tune.report(scores, checks)
        for name, key in zip(names, tune.METRICS, strict=True):
            self.assertEqual(result["candidates"][name]["failed"], [key])
            self.assertNotIn(name, result["eligible"])

    def test_tie_order_and_strict_boundary(self):
        def item(score, count, guard=None):
            return {"ndcg@10": score, "passed": True, "n_params": count, "guard": guard}
        records = {
            "high": item(81.0, 2), "guard": item(80.99, 1, "code"),
            "simple": item(80.94, 1), "close": item(80.901, 1), "boundary": item(80.9, 0),
        }
        eligible, tied, winner = tune.select(records)
        self.assertEqual(eligible, list(records))
        self.assertEqual(tied, list(records)[:-1])
        self.assertEqual(winner, "simple")
        records["guard"]["n_params"] = 0
        self.assertEqual(tune.select(records)[2], "guard")

    @needs_table
    def test_archive_and_official_replay(self):
        archive = json.loads(tune.ARCHIVE.read_text(encoding="utf-8"))
        records = archive["candidates"]
        self.assertEqual(records.keys(), tune.CANDIDATES.keys())
        self.assertEqual(archive["queries"], 11406)
        self.assertEqual(archive["cnc_before"], tune.BEFORE)
        self.assertEqual(records["equal"]["cnc"], tune.BEFORE)
        # 全量重算，包括被数控门槛排除的候选和三个对照。
        scores = tune.compare(*tune.load_visible())
        checks = {k: v["cnc"] for k, v in records.items()}
        for name, (method, params) in tune.CANDIDATES.items():
            r = records[name]
            self.assertEqual(r["params"], params)
            self.assertEqual(r["method"], method)
            self.assertEqual(set(r["cnc"]), set(tune.METRICS))
            self.assertLessEqual(r["n_params"], 2)
            self.assertAlmostEqual(r["ndcg@10"], scores[name], places=10)
        for k, expected in (("equal", 77.65297), ("dense", 81.75257), (tune.V1, 83.20903)):
            self.assertAlmostEqual(scores[k], expected, places=5)
        self.assertEqual(checks[tune.V1], dict(tune.BEFORE, mrr=0.962, extra_kept=1))
        archived_scores = {k: v["ndcg@10"] for k, v in records.items()}
        self.assertEqual(archive, tune.report(archived_scores, checks))
        winner = archive["protocol_winner"]
        self.assertEqual(DEFAULT, Rule(records[winner]["method"], **records[winner]["params"]))
        self.assertGreater(scores[winner], scores[tune.V1])
        self.assertGreater(scores[winner], scores["dense"])
        official = json.loads((tune.HERE / "cnc.json").read_text(encoding="utf-8"))
        self.assertTrue(official["passed"])
        for key, expected in (("before", tune.BEFORE), ("after", checks[winner])):
            self.assertEqual(official[key], dict(expected, positive=305, negative=308))
        self.assertEqual(checks[winner]["extra_kept"], 0)
        self.assertGreaterEqual(checks[winner]["mrr"], 0.982)


class PerformanceTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("industrial_rag"), "需要项目源码")
    def test_100k_per_channel(self):
        # 直接计时生产实现，交替顺序、各预热一次后比较中位数。
        tempfile.tempdir = str(tune.HERE)
        from industrial_rag.retrieval.hybrid import _fuse

        n = 100_000
        keys = [f"p{i}" for i in range(n + n // 2)]
        lexical = {keys[i]: (i, 50.0 - 49.0 * i / n) for i in range(n)}
        dense = {keys[-i - 1]: (i + n, 0.9 - 0.7 * i / n) for i in range(n)}
        original = Timer(lambda: _fuse(lexical, dense))
        current = Timer(lambda: fuse(lexical, dense, "混合检索"))
        samples = {original: [], current: []}
        for timer in samples:
            timer.timeit(1)
        for i in range(7):
            for timer in ((original, current) if i % 2 else (current, original)):
                samples[timer].append(timer.timeit(1))
        old, new = (median(samples[t]) for t in (original, current))
        print(f"\n两路各 10 万条，原版 {old*1000:.2f} ms，默认 {new*1000:.2f} ms，倍率 {new/old:.3f}")
        self.assertLessEqual(new, old * 1.5)


if __name__ == "__main__":
    unittest.main()
