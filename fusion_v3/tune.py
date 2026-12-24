"""在 T2Retrieval 可见一半上比较候选，并回放 613 道数控开发题。规则见 PROTOCOL.md。

    OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 python -B tune.py
"""

from functools import partial
import importlib.util
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DISCOUNT = np.array([1 / math.log2(i + 2) for i in range(10)])
WEIGHTS, COVERS = (0.004, 0.005, 0.006, 0.007, 0.008), (0.2, 0.25, 0.3, 0.35)
GATE = {"top5": 305, "kept": 305, "refused": 308, "extra_kept": 0, "mrr": 0.982}
STATE = {}


def load(folder):
    name = f"frozen_{folder}"
    spec = importlib.util.spec_from_file_location(name, HERE.parent / folder / "fusion.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


v3 = load("fusion_v3")
GRID = {f"w{w:g}_c{c:g}": (w, c) for w in WEIGHTS for c in COVERS}


def table():
    with np.load(DATA / "fusion" / "t2.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    data["queries"] = json.loads((DATA / "fusion" / "t2-queries.json").read_text(encoding="utf-8"))
    with open(DATA / "t2retrieval" / "corpus.jsonl", encoding="utf-8") as f:
        data["texts"] = [json.loads(line)["text"] for line in f]
    return data


def fresh(count):
    """没有在试探中用过的可见题。试探用的是同一种子打乱后的前 4,000 道。"""
    mask = np.ones(count, bool)
    numbers = STATE["number"]
    used = set(np.random.default_rng(77).permutation(numbers)[:4000].tolist())
    mask[[i for i, n in enumerate(numbers) if int(n) in used]] = False
    return mask


def question(i):
    """一道题在全部候选下的 nDCG@10。候选表是两路各前 200 名的并集。"""
    d = STATE
    span = slice(d["offsets"][i], d["offsets"][i + 1])
    row, label, relevant = d["row"][span], d["label"][span], d["relevant"][i]
    cosine = d["dense_score"][span].astype(float)
    ranks, places = d["dense_rank"][span], d["bm25_rank"][span]
    score = np.where(places > 0, d["bm25_score"][span].astype(float), 0.0)
    best, ideal = cosine[ranks == 1][0], DISCOUNT[:min(10, relevant)].sum()

    def ndcg(values, rows=slice(None)):
        top = np.lexsort((row[rows], -values))[:10]
        return float((DISCOUNT[:len(top)] * label[rows][top]).sum() / ideal)

    parts, out = v3.units(d["queries"][i]), {}
    out["dense"] = ndcg(cosine)
    out["equal"] = ndcg(1 / (60 + ranks) + np.where(places > 0, 1 / (60 + np.maximum(places, 1)), 0.0))
    out["v2"] = ndcg(1 + cosine + 0.009 * (1 - best) * score)
    for w in WEIGHTS:
        base = 1 + cosine + (1 - best) * w * score
        top = np.lexsort((row, -base))[:v3.DEPTH]
        share = np.array(v3.coverage(parts, [v3.clean(d["texts"][r]) for r in row[top]]))
        for c in COVERS:
            out[f"w{w:g}_c{c:g}"] = ndcg(base[top] + (1 - best) * c * share, top)
    return out


def compare():
    with get_context("fork").Pool(14) as pool:
        rows = pool.map(question, range(len(STATE["queries"])), chunksize=40)
    return {name: 100 * np.array([r[name] for r in rows]) for name in rows[0]}


def with_text(module, retriever):
    """给融合函数补上读取原文的办法。数控记录用标题加整条正文。"""
    if "text" not in module.fuse.__code__.co_varnames[:4]:
        return module.fuse
    parents = retriever._parents
    return partial(module.fuse, text=lambda key, row: f"{parents[key].title}\n{parents[key].text}")


def replay(job):
    """回放一组候选。每个进程各自加载一次索引。"""
    import cnc_check
    names, detail = job
    retriever, cases = cnc_check.load()
    saved = np.load(cnc_check.SAVED)
    retriever.embedder = cnc_check.Replay(retriever.index.meta, saved["texts"].tolist(), saved["vectors"])
    out = {}
    for name in names:
        if name in GRID:
            fuse = partial(with_text(v3, retriever), bm25=GRID[name][0], cover=GRID[name][1])
        else:
            fuse = {"equal": None, "v1": load("fusion").fuse, "v2": load("fusion_v2").fuse,
                    "frozen": with_text(v3, retriever)}[name]
        rows = cnc_check.measure(retriever, cases, fuse)
        out[name] = (cnc_check.summary(rows), rows if detail else None)
    return out


def passes(counts):
    return all(counts[k] == GATE[k] if k == "extra_kept" else counts[k] >= GATE[k] for k in GATE)


def gates(names):
    parts = [([n for n in names[i::7]], False) for i in range(7)]
    with get_context("spawn").Pool(7) as pool:
        return {k: v[0] for part in pool.map(replay, parts) for k, v in part.items()}


def main():
    sys.path.insert(0, str(HERE.parent))
    STATE.update(table())
    scores = compare()
    checks = gates(["equal", "v1", "v2", *GRID])
    unseen = fresh(len(STATE["queries"]))
    records = {}
    for name, values in scores.items():
        counts = checks.get(name)
        records[name] = {"ndcg@10": round(float(values.mean()), 4), "unexplored": round(float(values[unseen].mean()), 4),
                         "cnc": {k: counts[k] for k in GATE} if counts else None,
                         "passed": bool(counts and passes(counts))}
    winner = max((n for n in GRID if records[n]["passed"]), key=lambda n: scores[n].mean())
    gap = scores[winner][unseen] - scores["v2"][unseen]
    result = {"questions": len(unseen), "unexplored_questions": int(unseen.sum()), "winner": winner,
              "gain_over_v2_unexplored": round(float(gap.mean()), 4),
              "standard_error": round(float(gap.std(ddof=1) / len(gap) ** 0.5), 4),
              "adopt": bool(gap.mean() >= 0.3), "v1_cnc": {k: checks["v1"][k] for k in GATE}, "candidates": records}
    (HERE / "candidates.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name in sorted(records, key=lambda n: -records[n]["ndcg@10"]):
        r = records[name]
        print(f"{name:12s} 可见 {r['ndcg@10']:.3f}  未试探 {r['unexplored']:.3f}  {'通过' if r['passed'] else '未过'} {r['cnc']}")
    print({k: v for k, v in result.items() if k != "candidates"})
    print("当前默认", (v3.BM25, v3.COVER), "应为", GRID[winner])


if __name__ == "__main__":
    main()
