"""冻结后的融合检验。规则见 FUSION_PROTOCOL.md，每个数据集只正式运行一次。

    python -I bench_fusion.py run fusion/fusion.py data/duretrieval data/work results/fusion/duretrieval
    python -I bench_fusion.py run fusion/fusion.py data/t2retrieval data/work-t2 results/fusion/t2-held 保留目录/t2.npz
    python -I bench_fusion.py score data/duretrieval/qrels.tsv results/fusion/duretrieval

四组排序都由完整排名算出：dense、bm25、hybrid（现有等权融合）、fused（新融合）。
"""
import gzip
import importlib.util
import json
import pickle
import sys
import time
from itertools import islice
from heapq import nsmallest
from multiprocessing import get_context
from pathlib import Path

import numpy as np

SYSTEMS = ("dense", "bm25", "hybrid", "fused")
STATE = {}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load(Path(__file__).with_name("bench.py"), "bench")


def answer(number):
    from industrial_rag.retrieval.hybrid import _fuse, _parent_ranking
    text, chunks, everything = STATE["asks"][number]["text"], STATE["chunks"], STATE["rows"]
    sparse = STATE["bm25"].score(text)
    cosine = np.einsum("ij,j->i", STATE["vectors"], STATE["queries"][number])
    lexical = _parent_ranking(sparse, everything[sparse > 0], chunks)
    dense = _parent_ranking(cosine, everything, chunks)

    def top(ranked):
        return [key for key, _ in nsmallest(bench.K, ranked.items(), key=lambda kv: (-kv[1][1], kv[1][0]))]

    clock = time.perf_counter()
    old = _fuse(lexical, dense)
    middle = time.perf_counter()
    new = STATE["fuse"](lexical, dense, text)
    end = time.perf_counter()
    return {"dense": list(islice(dense, bench.K)), "bm25": list(islice(lexical, bench.K)),
            "hybrid": top(old), "fused": top(new)}, middle - clock, end - middle


def run(fusion, data, work, out, held=None, workers="12"):
    from industrial_rag.index.bm25 import BM25
    out, work, started, clock = Path(out), Path(work), bench.now(), time.perf_counter()
    if (out / "run.json").exists():
        raise SystemExit("正式结果已存在，方案规定只运行一次")
    meta = json.loads((work / "embed.json").read_text())
    if meta["corpus_sha256"] != bench.digest(Path(data) / "corpus.jsonl"):
        raise SystemExit("向量与文本不是同一份数据")
    _, chunks, _ = bench.records(data)
    asks = bench.rows(Path(data) / "queries.jsonl")
    with (work / "bm25.pkl").open("rb") as handle:
        sparse = BM25(*pickle.load(handle))
    STATE.update(asks=asks, chunks=chunks, rows=np.arange(len(chunks), dtype=np.intp), bm25=sparse,
                 vectors=np.load(work / "vectors.npy"), queries=np.load(work / "queries.npy"),
                 fuse=load(fusion, "fusion_candidate").fuse)
    numbers = np.load(held)["number"].tolist() if held else list(range(len(asks)))
    results, old, new = [], [], []
    with get_context("fork").Pool(int(workers)) as pool:
        for ranked, before, after in pool.imap(answer, numbers, chunksize=5):
            results.append(ranked)
            old.append(before)
            new.append(after)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        with gzip.GzipFile(out / "runs" / f"{system}.trec.gz", "wb", mtime=0) as handle:
            for number, ranked in zip(numbers, results, strict=True):
                for place, key in enumerate(ranked[system], 1):
                    handle.write(f"{asks[number]['id']} Q0 {key} {place} {bench.K + 1 - place} {system}\n".encode())
    bench.write_json(out / "run.json", {
        "started": started, "finished": bench.now(), "seconds": round(time.perf_counter() - clock, 1),
        "queries": len(numbers), "protocol_sha256": bench.digest(Path(__file__).with_name("FUSION_PROTOCOL.md")),
        "fusion_sha256": bench.digest(fusion), "script_sha256": bench.digest(__file__),
        "project_code_sha256": bench.code_version(), "embedding_digest": meta["digest"],
        "median_ms": {"existing_fuse": round(1000 * float(np.median(old)), 1), "new_fuse": round(1000 * float(np.median(new)), 1)},
        "runs_sha256": {s: bench.digest(out / "runs" / f"{s}.trec.gz") for s in SYSTEMS}})
    print(f"完成 {len(numbers)} 题 {time.perf_counter() - clock:.0f}s")


def score(qrels, out, check=""):
    out, everything = Path(out), bench.load_qrels(qrels)
    runs = {}
    for system in SYSTEMS:
        ranked = {}
        for line in gzip.open(out / "runs" / f"{system}.trec.gz", "rt", encoding="utf-8"):
            query, _, key, place, _, _ = line.split()
            found = ranked.setdefault(query, [])
            if query not in everything or int(place) != len(found) + 1 or key in found:
                raise SystemExit(f"{system} 有未知问题、跳号或重复 {line}")
            found.append(key)
        runs[system] = ranked
    # dense 对每题都返回结果，所以它的题目就是本次检验的全部题目。
    order = sorted(runs["dense"])
    if len(order) != json.loads((out / "run.json").read_text())["queries"]:
        raise SystemExit("题数与运行记录不符")
    table = {s: np.array([bench.measures(runs[s].get(q, ()), everything[q]) for q in order]) for s in SYSTEMS}
    rng = np.random.default_rng(bench.SEED)
    sampled = {s: [] for s in SYSTEMS}
    for _ in range(100):
        picks = rng.integers(0, len(order), size=(bench.RESAMPLES // 100, len(order)), dtype=np.int32)
        for s in SYSTEMS:
            sampled[s].append(table[s][:, 0][picks].mean(axis=1))
    sampled = {s: np.concatenate(v) for s, v in sampled.items()}

    def interval(values):
        return [round(100 * float(x), 2) for x in np.percentile(values, (2.5, 97.5))]

    report = {"queries": len(order), "systems": {s: {n: round(100 * float(table[s][:, i].mean()), 2)
              for i, n in enumerate(bench.NAMES)} | {"ndcg@10_ci95": interval(sampled[s])} for s in SYSTEMS},
              "differences_ndcg@10": {}}
    for left, right in (("fused", "dense"), ("fused", "hybrid"), ("hybrid", "dense")):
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
    for s, v in report["systems"].items():
        print(f"{s:7s}", "  ".join(f"{n} {v[n]:6.2f}" for n in bench.NAMES), "  95% CI", v["ndcg@10_ci95"])
    for name, gap in report["differences_ndcg@10"].items():
        print(f"{name:13s} {gap['mean']:+.2f}  95% CI {gap['ci95']}  变好 {gap['better']} 变差 {gap['worse']}")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
