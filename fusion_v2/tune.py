"""对可见 T2 候选表评分，逐项回放数控开发题并按五项门槛选型。"""

from decimal import Decimal
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

import fusion
from fusion import K

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "fusion"
ARCHIVE = HERE / "candidates.json"
V1 = "v1_code_w0.15_g300"
METRICS = ("top5", "kept", "refused", "extra_kept", "mrr")
BEFORE = dict(zip(METRICS, (305, 305, 308, 0, 0.982)))
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[np.inf, DISCOUNT.cumsum()]
sys.dont_write_bytecode = True


def load_v1():
    spec = importlib.util.spec_from_file_location("frozen_v1", HERE.parent / "fusion" / "fusion.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v1 = load_v1()
CANDIDATES = {
    "equal": ("rrf", {"bm25": 0.5, "gap": 0}),
    "dense": ("rrf", {"bm25": 0.0, "gap": 0}),
    V1: ("v1", {"bm25": v1.DEFAULT.bm25, "gap": v1.DEFAULT.gap}),
}
for method, grid in {
    "raw": (0.002, 0.0025, 0.003, 0.0035, 0.004, 0.005),
    "relative": (0.06, 0.08, 0.09, 0.1, 0.12, 0.15),
    "root": (0.014, 0.016, 0.018),
    "squared": (0.05, 0.06, 0.07, 0.08),
    "quadratic": (0.0015, 0.002, 0.0025),
    "margin": (0.008, 0.009, 0.01, 0.012),
    "margin_root": (0.04, 0.05, 0.06),
    "margin_relative": (0.20, 0.24, 0.28, 0.32),
}.items():
    for weight in grid:
        CANDIDATES[f"{method}_{weight:g}"] = (method, dict(weight=weight))
for offset, grid in ((20, (0.45, 0.5)), (40, (0.6, 0.7))):
    for weight in grid:
        CANDIDATES[f"margin_relative_{weight:g}_s{offset}"] = (
            "margin_relative", dict(weight=weight, offset=offset))


def scalar(name):
    method, params = CANDIDATES[name]
    if method == "rrf":
        return partial(v1.fuse, rule=v1.Rule(**params))
    if method == "v1":
        return v1.fuse
    return partial(fusion.fuse, rule=fusion.Rule(method, **params))


def load_visible():
    queries = json.loads((DATA / "t2-queries.json").read_text(encoding="utf-8"))
    with np.load(DATA / "t2.npz", allow_pickle=False) as f:
        table = {k: f[k] for k in ("offsets", "row", "dense_rank", "dense_score",
                                    "bm25_rank", "bm25_score", "label", "relevant")}
    if len(queries) != 11406:
        raise ValueError("可见题数不符")
    return table, queries


class Batch:
    """每题一行，保留并集之外造成的跳号。缺席名次为 0，填充行另行屏蔽。"""

    def __init__(self, table, queries, lo, hi):
        off = np.asarray(table["offsets"][lo:hi + 1], dtype=np.int64)
        counts = np.diff(off)
        valid = np.arange(max(10, counts.max())) < counts[:, None]
        self.valid = valid

        def matrix(key, dtype=np.float64, fill=0):
            out = np.full(valid.shape, fill, dtype=dtype)
            out[valid] = table[key][off[0]:off[-1]]
            return out

        self.row = matrix("row", np.int64, -1)
        self.label = matrix("label")
        self.ideal = IDEAL[np.minimum(10, table["relevant"][lo:hi]).astype(np.int64)]
        self.guard = np.array([v1.has_identifier(q, v1.DEFAULT.guard) for q in queries[lo:hi]])[:, None]
        self.br = matrix("bm25_rank")
        self.dr = matrix("dense_rank")
        self.b = np.where(self.br > 0, matrix("bm25_score"), 0.0)
        self.c = matrix("dense_score")
        self.b1 = self.b.max(axis=1, keepdims=True)
        self.c1 = np.where(self.dr == 1, self.c, 0.0).sum(axis=1, keepdims=True)
        self.has_dense = (self.dr > 0).any(axis=1, keepdims=True)
        self.best = np.where(self.has_dense, 1 + self.c1, 0.0)
        self.cosine = np.where(self.dr > 0, 1 + self.c, 0.0)

    def scores(self, name):
        method, p = CANDIDATES[name]
        if method in ("v1", "rrf"):
            w, gap = 2 * p["bm25"], p["gap"]
            if method == "v1":
                w = np.where(self.guard, 1.0, w)
                gap = np.where(self.guard, 0, gap)
            w = np.where(self.has_dense, w, 1.0)
            gap_loss = np.where(self.dr > 0, self.c1 - self.c, 0.0)
            return (np.where(self.br > 0, w / (K + self.br), 0.0)
                    + np.where(self.dr > 0, (2 - w) / (K + self.dr + gap * gap_loss), 0.0))
        w = p["weight"]
        b = np.where(self.b1 > 0, self.b1, 1.0)
        if method in ("relative", "quadratic"):
            w = w / b
        elif method == "root":
            w = w / np.sqrt(b)
        elif method == "squared":
            w = w / (b * b)
        elif method == "margin":
            w = w * (1.0 - self.c1)
        elif method == "margin_root":
            w = w * (1.0 - self.c1) / np.sqrt(b)
        elif method == "margin_relative":
            w = w * (1.0 - self.c1) / (b + p.get("offset", 0.0))
        elif method != "raw":
            raise ValueError(method)
        alpha = np.where(self.b1 > 0, w, 0.0)
        square = method in ("squared", "quadratic")
        total = self.best + alpha * (self.b1 * self.b1 if square else self.b1)
        scale = (2 / (K + 1)) / np.where(total > 0, total, np.inf)
        return (scale * alpha) * (self.b * self.b if square else self.b) + scale * self.cosine

    def top10(self, name):
        scores = self.scores(name)
        scores[~self.valid] = -np.inf
        return np.lexsort((self.row, -scores), axis=1)[:, :10]

    def ndcg(self, name):
        labels = np.take_along_axis(self.label, self.top10(name), axis=1)
        return (labels * DISCOUNT).sum(axis=1) / self.ideal


def compare(table, queries, names=None, batch_size=512):
    n = len(queries)
    off = table["offsets"]
    if not n or len(off) != n + 1 or len(table["relevant"]) != n:
        raise ValueError("题目数、偏移量或相关数不一致")
    if off[0] or off[-1] != len(table["row"]) or np.any(np.diff(off) < 0):
        raise ValueError("候选表偏移量有误")
    totals = dict.fromkeys(CANDIDATES if names is None else names, 0.0)
    for lo in range(0, n, batch_size):
        batch = Batch(table, queries, lo, min(lo + batch_size, n))
        for name in totals:
            totals[name] += float(batch.ndcg(name).sum())
    return {name: 100 * total / n for name, total in totals.items()}


def replay(names):
    """复用正式 check 的问题、嵌入、排序、子块选择、加票与证据门控。"""
    # load 会切换工作目录、扩充模块路径。把分词器缓存也限制在本目录。
    cwd, paths, temp = Path.cwd(), sys.path.copy(), tempfile.tempdir
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        try:
            tempfile.tempdir = scratch
            sys.path.insert(0, str(HERE.parent))
            import cnc_check
            retriever, cases = cnc_check.load()
        finally:
            os.chdir(cwd)
            sys.path[:] = paths
            tempfile.tempdir = temp
    retriever.embedder.close()
    with np.load(cnc_check.SAVED, allow_pickle=False) as saved:
        retriever.embedder = cnc_check.Replay(retriever.index.meta, saved["texts"].tolist(), saved["vectors"])
    for name in names:
        summary = cnc_check.summary(cnc_check.measure(retriever, cases, scalar(name)))
        if (summary["positive"], summary["negative"]) != (305, 308):
            raise ValueError("数控题数不符")
        counts = {key: summary[key] for key in METRICS}
        if name == "equal" and counts != BEFORE:
            raise ValueError("等权对照与任务不符")
        yield name, counts


def select(records):
    """按原始分排序，只在距最高分严格小于 0.1 的组中应用优先级。"""
    scores = {k: v["ndcg@10"] for k, v in records.items() if v["passed"]}
    eligible = sorted(scores, key=scores.get, reverse=True)
    if not eligible:
        raise ValueError("没有过关的候选，需复核等权基准")
    best = Decimal(str(scores[eligible[0]]))
    tied = [k for k in eligible if best - Decimal(str(scores[k])) < Decimal("0.1")]
    winner = min(tied, key=lambda k: (records[k]["n_params"], bool(records[k]["guard"]), -scores[k]))
    return eligible, tied, winner


def report(scores, checks):
    records = {}
    for name, (method, params) in CANDIDATES.items():
        counts = checks[name]
        failed = [k for k in METRICS if (counts[k] != 0 if k == "extra_kept" else counts[k] < BEFORE[k])]
        records[name] = dict(method=method, params=params,
                             n_params=0 if method == "rrf" else len(params),
                             guard=v1.DEFAULT.guard if method == "v1" else None,
                             **{"ndcg@10": scores[name]}, cnc=counts, failed=failed, passed=not failed)
    eligible, tied, winner = select(records)
    return dict(k=K, scale=100, queries=11406, cnc_before=BEFORE, candidates=records,
                eligible=eligible, tied=tied, protocol_winner=winner, recommendation=winner,
                delta_vs_dense=scores[winner] - scores["dense"], delta_vs_v1=scores[winner] - scores[V1],
                delta_vs_equal=scores[winner] - scores["equal"])


def freeze(name):
    """只替换默认参数行。输入未变时重跑不改动源文件。"""
    method, params = CANDIDATES[name]
    if method in ("rrf", "v1"):
        raise ValueError("对照项胜出，不能将其冻结为连续融合")
    rule = fusion.Rule(method, **params)
    if rule == fusion.DEFAULT:
        return
    path = HERE / "fusion.py"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    i, = [i for i, line in enumerate(lines) if line.startswith("DEFAULT = ")]
    args = ", ".join(f"{key}={value!r}" for key, value in params.items())
    lines[i] = f'DEFAULT = Rule("{method}", {args})\n'
    path.write_text("".join(lines), encoding="utf-8")


def main():
    scores = compare(*load_visible())
    checks = {}
    for name, counts in replay(sorted(scores, key=scores.get, reverse=True)):
        print(name, f"{scores[name]:.5f}", counts, flush=True)
        checks[name] = counts
    result = report(scores, checks)
    ARCHIVE.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    freeze(result["protocol_winner"])
    print("按协议选定", result["protocol_winner"])


if __name__ == "__main__":
    main()
