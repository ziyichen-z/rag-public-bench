"""在 T2 可见半集上比较全部候选，按数控门槛和并列规则选择默认方案。"""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

from fusion import EQUAL, GUARDS, K, Rule, fuse, has_identifier


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "fusion"

# 原 18 项和新增 12 项使用同一命名规则。
CANDIDATES = {"equal": EQUAL, "dense": Rule(0.0)}


def add(guard, weight, gap):
    name = (f"{guard}_" if guard else "") + f"w{weight:g}" + (f"_g{gap}" if gap else "")
    CANDIDATES[name] = Rule(weight, gap, guard)


for guard in (None, "id"):
    for gap, weights in ((0, (0.025, 0.05, 0.10, 0.20)), (600, (0.10, 0.20)), (1800, (0.10, 0.20))):
        for weight in weights:
            add(guard, weight, gap)

for guard, settings in (
    (None, ((0.25, 600), (0.30, 900))),
    ("id", ((0.15, 300), (0.20, 900))),
    ("mixed", ((0.15, 300), (0.20, 600), (0.20, 900))),
    ("code", ((0.10, 0), (0.15, 300), (0.15, 600), (0.20, 600), (0.20, 900))),
):
    for weight, gap in settings:
        add(guard, weight, gap)

METRICS = ("top5", "kept", "refused")


def check_cnc(candidates):
    """复用 cnc_check.check 的离线回放和汇总逻辑，只输出门槛所需的总数。"""
    sys.path.insert(0, str(HERE.parent))
    import cnc_check

    retriever, cases = cnc_check.load()
    retriever.embedder.close()
    with np.load(cnc_check.SAVED, allow_pickle=False) as saved:
        retriever.embedder = cnc_check.Replay(
            retriever.index.meta, saved["texts"].tolist(), saved["vectors"]
        )

    def counts(fn=None):
        totals = cnc_check.summary(cnc_check.measure(retriever, cases, fn))
        if totals["positive"] + totals["negative"] != 613:
            raise ValueError("数控题数与协议不符")
        return tuple(totals[k] for k in METRICS)

    print("before", counts(), flush=True)
    for name, rule in candidates.items():
        print(name, counts(partial(fuse, rule=rule)), flush=True)


# 仅记录 613 题离线回放的三项总数，顺序与 METRICS 相同。
CNC_BEFORE = (305, 305, 308)
CNC = {
    "equal": (305, 305, 308),
    "dense": (304, 303, 308),
    "w0.025": (304, 303, 308),
    "w0.05": (304, 303, 308),
    "w0.1": (305, 304, 308),
    "w0.2": (305, 304, 308),
    "w0.1_g600": (304, 303, 308),
    "w0.2_g600": (305, 304, 308),
    "w0.1_g1800": (304, 303, 308),
    "w0.2_g1800": (305, 304, 308),
    "id_w0.025": (304, 304, 308),
    "id_w0.05": (304, 304, 308),
    "id_w0.1": (305, 305, 308),
    "id_w0.2": (305, 305, 308),
    "id_w0.1_g600": (304, 304, 308),
    "id_w0.2_g600": (305, 305, 308),
    "id_w0.1_g1800": (304, 304, 308),
    "id_w0.2_g1800": (305, 305, 308),
    "w0.25_g600": (305, 304, 308),
    "w0.3_g900": (305, 304, 308),
    "id_w0.15_g300": (305, 305, 308),
    "id_w0.2_g900": (305, 305, 308),
    "mixed_w0.15_g300": (305, 305, 308),
    "mixed_w0.2_g600": (305, 305, 308),
    "mixed_w0.2_g900": (305, 305, 308),
    "code_w0.1": (305, 305, 308),
    "code_w0.15_g300": (305, 305, 308),
    "code_w0.15_g600": (305, 305, 308),
    "code_w0.2_g600": (305, 305, 308),
    "code_w0.2_g900": (305, 305, 308),
}

DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))
IDEAL = np.r_[np.inf, DISCOUNTS.cumsum()]  # 无相关项的题计零分


class Batch:
    """一个批次每题占一行，保留两路的真实名次，包括 200 以后的跳号。"""

    def __init__(self, table, queries, lo, hi):
        offsets = np.asarray(table["offsets"][lo:hi + 1], dtype=np.int64)
        counts = np.diff(offsets)
        width = max(10, counts.max())
        mask = np.arange(width) < counts[:, None]

        def matrix(key, dtype, fill=0):
            values = np.full(mask.shape, fill, dtype=dtype)
            values[mask] = table[key][offsets[0]:offsets[-1]]
            return values

        self.row = matrix("row", np.int64, -1)
        self.label = matrix("label", np.float64)
        self.ideal = IDEAL[np.minimum(10, table["relevant"][lo:hi]).astype(np.int64)]
        self.protected = {
            guard: np.array([has_identifier(q, guard) for q in queries[lo:hi]])[:, None]
            for guard in GUARDS
        }
        bm = matrix("bm25_rank", np.float64)
        dense = matrix("dense_rank", np.float64)
        similarity = matrix("dense_score", np.float64)
        self.lex_den = np.where(bm > 0, K + bm, np.inf)
        self.dense_den = np.where(mask, K + dense, np.inf)
        first = np.argmax(dense == 1, axis=1)
        best = similarity[np.arange(len(counts)), first]
        self.delta = best[:, None] - similarity

    def top10(self, rule):
        lexical, gap = 2.0 * rule.bm25, rule.gap
        if rule.guard:
            mask = self.protected[rule.guard]
            lexical = np.where(mask, 1.0, lexical)
            gap = np.where(mask, 0, gap)
        den = self.dense_den + gap * self.delta if rule.gap else self.dense_den
        scores = lexical / self.lex_den + (2.0 - lexical) / den
        return np.lexsort((self.row, -scores), axis=1)[:, :10]

    def ndcg(self, rule):
        labels = np.take_along_axis(self.label, self.top10(rule), axis=1)
        return (labels * DISCOUNTS).sum(axis=1) / self.ideal


def compare(table, queries, batch_size=512):
    """返回百分制平均 nDCG@10，包括未通过数控门槛的对照项。"""
    n = len(queries)
    offsets = table["offsets"]
    if not n or len(offsets) != n + 1 or len(table["relevant"]) != n:
        raise ValueError("题目数、偏移量或相关数不一致")
    if offsets[0] != 0 or offsets[-1] != len(table["row"]) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("候选偏移量有误")
    totals = dict.fromkeys(CANDIDATES, 0.0)
    for lo in range(0, n, batch_size):
        batch = Batch(table, queries, lo, min(lo + batch_size, n))
        for name, rule in CANDIDATES.items():
            totals[name] += float(batch.ndcg(rule).sum())
    return {name: 100.0 * total / n for name, total in totals.items()}


def report(scores, before, checks):
    """先过数控门槛，再对距最高分严格小于 0.1 分的项目按协议打破并列。"""
    records = {}
    for name, rule in CANDIDATES.items():
        counts = checks[name]
        failed = [k for k, x, y in zip(METRICS, counts, before, strict=True) if x < y]
        records[name] = {
            "method": "identifier_rrf" if rule.guard else "rrf",
            "guard": rule.guard,
            "params": {"bm25": rule.bm25, "gap": rule.gap},
            "n_params": 0 if name in ("equal", "dense") else 1 + int(rule.gap != 0),
            "ndcg@10": scores[name],
            "cnc": dict(zip(METRICS, counts)),
            "failed": failed,
            "passed": not failed,
        }
    eligible = [name for name, record in records.items() if record["passed"]]
    eligible.sort(key=scores.get, reverse=True)
    best = scores[eligible[0]]
    tied = [name for name in eligible if scores[name] + 0.1 > best]
    # 参数个数和权重都相同时保留原始分数次序。
    winner = min(tied, key=lambda name: (records[name]["n_params"], -CANDIDATES[name].bm25))
    return {
        "k": K, "scale": 100, "cnc_before": dict(zip(METRICS, before)),
        "candidates": records, "eligible": eligible, "tied": tied,
        "protocol_winner": winner, "recommendation": winner,
        "delta_vs_dense": scores[winner] - scores["dense"],
        "delta_vs_equal": scores[winner] - scores["equal"],
    }


def load_visible():
    """仅加载指定的 T2 可见半集，保留原始名次和分数供逐题复核。"""
    queries = json.loads((DATA / "t2-queries.json").read_text(encoding="utf-8"))
    with np.load(DATA / "t2.npz", allow_pickle=False) as src:
        table = {k: src[k] for k in (
            "offsets", "row", "dense_rank", "dense_score", "bm25_rank", "bm25_score", "label", "relevant"
        )}
    return table, queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnc", action="store_true", help="仅重放公开数控开发题")
    if parser.parse_args().cnc:
        check_cnc(CANDIDATES)
        return
    table, queries = load_visible()
    scores = compare(table, queries)
    result = report(scores, CNC_BEFORE, CNC)
    result["queries"] = len(queries)
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (HERE / "candidates.json").write_text(content + "\n", encoding="utf-8")
    for name in sorted(scores, key=scores.get, reverse=True):
        failed = result["candidates"][name]["failed"]
        print(f"{name:20} {scores[name]:.5f}", ",".join(failed) or "通过")
    print("按协议选定", result["protocol_winner"], f"比纯向量 {result['delta_vs_dense']:+.5f} 分")


if __name__ == "__main__":
    main()
