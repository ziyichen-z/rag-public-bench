"""在同一次运行里检验几个已冻结的融合，规则见 fusion_v3/PROTOCOL.md。

    python -I compare.py run data/duretrieval data/work results/fusion_v3/duretrieval - v2=fusion_v2/fusion.py v3=fusion_v3/fusion.py
    python -I compare.py score data/duretrieval/qrels.tsv results/fusion_v3/duretrieval results/fusion/duretrieval

这些融合只看分数，不看名次，所以每题只需保留两路各前 1,000 名的并集。
运行时抽 48 题用完整排名重算，前十名必须完全一致。
对照组 dense、hybrid（原有等权）和 fused（第一版）取自已公布的排序。
"""
import gzip
import importlib.util
import json
import pickle
import sys
import time
from heapq import nsmallest
from multiprocessing import get_context
from pathlib import Path

import numpy as np

STATE, KEEP = {}, 1000


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bench = load(Path(__file__).with_name("bench.py"), "bench")


def answer(job):
    number, complete = job
    from industrial_rag.retrieval.hybrid import _parent_ranking
    text, chunks, everything = STATE["asks"][number]["text"], STATE["chunks"], STATE["rows"]
    sparse = STATE["bm25"].score(text)
    cosine = np.einsum("ij,j->i", STATE["vectors"], STATE["queries"][number])
    if complete or len(cosine) <= KEEP:
        rows = everything
    else:
        rows = np.union1d(np.argpartition(-cosine, KEEP)[:KEEP], np.argpartition(-sparse, KEEP)[:KEEP])
    lexical = _parent_ranking(sparse, rows[sparse[rows] > 0], chunks)
    dense = _parent_ranking(cosine, rows, chunks)
    out, cost = {}, {}
    for name, module in STATE["fusions"].items():
        clock = time.perf_counter()
        if "text" in module.fuse.__code__.co_varnames[:4]:
            result = module.fuse(lexical, dense, text, lambda key, row: chunks[row].text)
        else:
            result = module.fuse(lexical, dense, text)
        cost[name] = time.perf_counter() - clock
        out[name] = nsmallest(bench.K, result, key=lambda key: (-result[key][1], result[key][0]))
    return out, cost


def run(data, work, out, held, *fusions):
    from industrial_rag.index.bm25 import BM25
    out, work, started, clock = Path(out), Path(work), bench.now(), time.perf_counter()
    if (out / "run.json").exists():
        raise SystemExit("正式结果已存在，方案规定只运行一次")
    meta = json.loads((work / "embed.json").read_text())
    if meta["corpus_sha256"] != bench.digest(Path(data) / "corpus.jsonl"):
        raise SystemExit("向量与文本不是同一份数据")
    paths = dict(item.split("=", 1) for item in fusions)
    _, chunks, _ = bench.records(data)
    asks = bench.rows(Path(data) / "queries.jsonl")
    with (work / "bm25.pkl").open("rb") as handle:
        sparse = BM25(*pickle.load(handle))
    STATE.update(asks=asks, chunks=chunks, rows=np.arange(len(chunks), dtype=np.intp), bm25=sparse,
                 vectors=np.load(work / "vectors.npy"), queries=np.load(work / "queries.npy"),
                 fusions={name: load(path, f"frozen_{name}") for name, path in paths.items()})
    numbers = list(range(len(asks))) if held == "-" else np.load(held)["number"].tolist()
    sample = np.random.default_rng(bench.SEED).choice(len(numbers), min(48, len(numbers)), replace=False).tolist()
    jobs = [(n, False) for n in numbers] + [(numbers[i], True) for i in sample]
    with get_context("fork").Pool(14) as pool:
        results = pool.map(answer, jobs, chunksize=8)
    quick, full = results[:len(numbers)], results[len(numbers):]
    for i, (ranked, _) in zip(sample, full, strict=True):
        if ranked != quick[i][0]:
            raise SystemExit(f"第 {i} 题的快速排名与完整排名不一致")
    (out / "runs").mkdir(parents=True, exist_ok=True)
    for name in paths:
        with gzip.GzipFile(out / "runs" / f"{name}.trec.gz", "wb", mtime=0) as handle:
            for number, (ranked, _) in zip(numbers, quick, strict=True):
                for place, key in enumerate(ranked[name], 1):
                    handle.write(f"{asks[number]['id']} Q0 {key} {place} {bench.K + 1 - place} {name}\n".encode())
    bench.write_json(out / "run.json", {
        "started": started, "finished": bench.now(), "seconds": round(time.perf_counter() - clock, 1),
        "queries": len(numbers), "full_ranking_checks": len(sample), "script_sha256": bench.digest(__file__),
        "fusion_sha256": {name: bench.digest(path) for name, path in paths.items()},
        "protocol_sha256": bench.digest(Path(__file__).with_name("fusion_v3") / "PROTOCOL.md"),
        "median_ms_full_ranking": {n: round(1000 * float(np.median([c[n] for _, c in full])), 1) for n in paths},
        "project_code_sha256": bench.code_version(), "embedding_digest": meta["digest"],
        "runs_sha256": {n: bench.digest(out / "runs" / f"{n}.trec.gz") for n in paths}})
    print(f"完成 {len(numbers)} 题，{len(sample)} 题完整排名核对一致，{time.perf_counter() - clock:.0f}s")


def read(path):
    ranked = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            query, _, key, place, _, _ = line.split()
            found = ranked.setdefault(query, [])
            if int(place) != len(found) + 1 or key in found:
                raise SystemExit(f"{path} 跳号或重复 {line}")
            found.append(key)
    return ranked


def score(qrels, out, reference, check=""):
    out, relevant = Path(out), bench.load_qrels(qrels)
    meta = json.loads((out / "run.json").read_text())
    runs = {n: read(Path(reference) / "runs" / f"{n}.trec.gz") for n in ("dense", "hybrid", "fused")}
    runs |= {n: read(out / "runs" / f"{n}.trec.gz") for n in meta["fusion_sha256"]}
    order = sorted(runs["dense"])
    if len(order) != meta["queries"] or any(not set(r) <= set(order) for r in runs.values()):
        raise SystemExit("题目与对照组不一致")
    table = {n: np.array([bench.measures(r.get(q, ()), relevant[q]) for q in order]) for n, r in runs.items()}
    rng, sampled = np.random.default_rng(bench.SEED), {n: [] for n in runs}
    for _ in range(100):
        picks = rng.integers(0, len(order), size=(bench.RESAMPLES // 100, len(order)), dtype=np.int32)
        for n in runs:
            sampled[n].append(table[n][:, 0][picks].mean(axis=1))
    sampled = {n: np.concatenate(v) for n, v in sampled.items()}

    def interval(values):
        return [round(100 * float(x), 2) for x in np.percentile(values, (2.5, 97.5))]

    report = {"queries": len(order), "systems": {n: {m: round(100 * float(table[n][:, i].mean()), 2)
              for i, m in enumerate(bench.NAMES)} | {"ndcg@10_ci95": interval(sampled[n])} for n in runs},
              "differences_ndcg@10": {}}
    for left, right in (("v3", "v2"), ("v3", "dense"), ("v2", "dense"), ("v2", "fused"), ("v3", "hybrid")):
        if left in table and right in table:
            gap = table[left][:, 0] - table[right][:, 0]
            report["differences_ndcg@10"][f"{left}-{right}"] = {
                "mean": round(100 * float(gap.mean()), 2), "ci95": interval(sampled[left] - sampled[right]),
                "better": int((gap > 1e-12).sum()), "worse": int((gap < -1e-12).sum())}
    if check == "--check":
        if json.loads((out / "metrics.json").read_text(encoding="utf-8")) != report:
            raise SystemExit("重新计分与已保存的 metrics.json 不一致")
        print("重新计分一致")
    else:
        bench.write_json(out / "metrics.json", report)
    for n, v in report["systems"].items():
        print(f"{n:7s}", "  ".join(f"{m} {v[m]:6.2f}" for m in bench.NAMES), "  95% CI", v["ndcg@10_ci95"])
    for n, gap in report["differences_ndcg@10"].items():
        print(f"{n:10s} {gap['mean']:+.2f}  95% CI {gap['ci95']}  变好 {gap['better']} 变差 {gap['worse']}")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
