"""DuRetrieval 检索评测。方案见 PROTOCOL.md。

    python -I bench.py embed data/duretrieval data/work      需要 Ollama 与 bge-m3
    python -I bench.py index data/duretrieval data/work      只用 CPU
    python -I bench.py rank  data/duretrieval data/work results
    python -I bench.py score data/duretrieval/qrels.tsv results    只需要 numpy
"""
import hashlib
import json
import math
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from heapq import nsmallest
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np

K = 10
LIMIT = 2000
MODEL = "bge-m3:latest"
SEED = 20261223
RESAMPLES = 10_000
SYSTEMS = ("dense", "bm25", "hybrid", "pipeline")
PUBLISHED = {"dense": 84.03, "hybrid": 84.52}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def code_version():
    """项目源码的合并指纹，工作区有未提交改动时仍能对上。"""
    import industrial_rag
    root = Path(industrial_rag.__file__).parent
    total = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        total.update(f"{path.relative_to(root).as_posix()}\0{digest(path)}\n".encode())
    return total.hexdigest()


def records(data):
    """每段文本一条父记录、一个子块，不附加任何数控元数据。"""
    from industrial_rag.index.store import searchable_text
    from industrial_rag.models import ChunkRecord, ParentRecord
    parents, chunks, texts = {}, [], []
    for doc in rows(Path(data) / "corpus.jsonl"):
        key = doc["id"]
        parent = ParentRecord(parent_id=key, document_id="duretrieval", source_path="", title=doc["title"],
                              text=doc["text"], pagination_available=False, quote_anchor="")
        chunk = ChunkRecord(chunk_id=f"{key}.0", parent_id=key, text=doc["text"],
                            pagination_available=False, quote_anchor="")
        parents[key] = parent
        chunks.append(chunk)
        texts.append(searchable_text(parent, chunk))
    return parents, tuple(chunks), texts


def embed(data, work):
    import httpx
    from industrial_rag.index.embedder import EmbeddingError, OllamaEmbedder
    url, work = os.environ["INDUSTRIAL_RAG_OLLAMA_URL"], Path(work)
    work.mkdir(parents=True, exist_ok=True)
    texts = [t[:LIMIT] for t in records(data)[2]]
    asks = [q["text"] for q in rows(Path(data) / "queries.jsonl")]
    shortened, started, clock = {}, now(), time.perf_counter()

    with OllamaEmbedder(url, MODEL) as model:
        identity = model.identity()

        def batch(start):
            part = texts[start:start + 64]
            try:
                return model.embed(part)
            except EmbeddingError:
                out = []
                for i, text in enumerate(part, start):
                    while True:
                        try:
                            out.append(model.embed([text])[0])
                            break
                        except EmbeddingError:
                            if len(text) < 200:
                                raise
                            text = text[:int(len(text) * 0.9)]
                            shortened[i] = len(text)
                return np.stack(out)

        path, mark = work / "vectors.npy", work / "vectors.done"
        done = int(mark.read_text()) if mark.exists() and path.exists() else 0
        store = np.lib.format.open_memmap(path, mode="r+" if done else "w+", dtype=np.float32,
                                          shape=(len(texts), identity.dimension))
        with ThreadPoolExecutor(4) as pool:
            while done < len(texts):
                starts = range(done, min(done + 256, len(texts)), 64)
                for start, vectors in zip(starts, pool.map(batch, starts), strict=True):
                    store[start:start + len(vectors)] = vectors
                done = min(done + 256, len(texts))
                store.flush()
                mark.write_text(str(done))
                if done % 10240 == 0 or done == len(texts):
                    print(f"{done}/{len(texts)} {time.perf_counter() - clock:.0f}s", flush=True)
        queries = np.vstack([model.embed(asks[i:i + 64]) for i in range(0, len(asks), 64)])
        np.save(work / "queries.npy", queries)
        if model.identity() != identity:
            raise SystemExit("运行期间模型版本发生变化")
    norms = np.linalg.norm(store, axis=1)
    if not np.allclose(norms, 1, atol=1e-4) or queries.shape != (len(asks), identity.dimension):
        raise SystemExit("向量不完整")
    write_json(work / "embed.json", {
        "model": identity.name, "digest": identity.digest, "dimension": identity.dimension,
        "ollama": httpx.get(url + "/api/version", trust_env=False).json().get("version"),
        "started": started, "finished": now(), "seconds": round(time.perf_counter() - clock, 1),
        "char_limit": LIMIT, "over_limit": sum(len(t) == LIMIT for t in texts), "shortened": shortened,
        "corpus_sha256": digest(Path(data) / "corpus.jsonl"), "queries_sha256": digest(Path(data) / "queries.jsonl"),
    })
    print("完成", (work / "embed.json").read_text())


def index(data, work):
    from industrial_rag.index.bm25 import BM25
    from industrial_rag.index.tokenizer import tokenize
    texts, work, clock = records(data)[2], Path(work), time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    tokenize("预热词典")
    with get_context("fork").Pool(12) as pool:
        tokens = pool.map(tokenize, texts, chunksize=400)
    lengths, postings = [], defaultdict(lambda: ([], []))
    for row, words in enumerate(tokens):
        lengths.append(len(words))
        for term, count in Counter(words).items():
            postings[term][0].append(row)
            postings[term][1].append(count)
    # 分词并行后自行合并，用前 1,000 段核对与项目的建库函数一致。
    small = BM25.build(texts[:1000])
    mine = {t: ([r for r in p[0] if r < 1000], p[1][:sum(r < 1000 for r in p[0])]) for t, p in postings.items()
            if p[0][0] < 1000}
    if lengths[:1000] != small.lengths.tolist() or mine != small.postings:
        raise SystemExit("并行建库与项目的 BM25.build 不一致")
    packed = {t: (np.asarray(r, np.int32), np.asarray(c, np.int32)) for t, (r, c) in postings.items()}
    with (work / "bm25.pkl").open("wb") as handle:
        pickle.dump((lengths, packed), handle, protocol=5)
    print(f"BM25 完成，词项 {len(packed)}，{time.perf_counter() - clock:.0f}s")


class Recorded:
    """先用已存的问题向量。流水线改写过的问题再调用同一个模型。"""

    model = MODEL

    def __init__(self, identity, vectors):
        self._identity, self._vectors, self._live = identity, vectors, None

    def identity(self):
        return self._identity

    def embed(self, texts):
        if all(t in self._vectors for t in texts):
            return np.stack([self._vectors[t] for t in texts])
        if self._live is None:
            from industrial_rag.index.embedder import OllamaEmbedder
            self._live = OllamaEmbedder(os.environ["INDUSTRIAL_RAG_OLLAMA_URL"], MODEL)
        return self._live.embed(texts)

    def close(self):
        """派生子进程前断开，避免多个进程共用一条连接而拿错向量。"""
        if self._live is not None:
            self._live.close()
            self._live = None


STATE = {}


def answer(item):
    """一个问题的四组排序。前三组不经过查询解析。"""
    from industrial_rag.retrieval.hybrid import _fuse, _parent_ranking
    number, text = item
    snapshot, retriever = STATE["snapshot"], STATE["retriever"]
    everything = STATE["rows"]
    lexical_scores = snapshot.bm25.score(text)
    dense_scores = np.einsum("ij,j->i", snapshot.vectors, STATE["queries"][number])
    lexical = _parent_ranking(lexical_scores, everything[lexical_scores > 0], snapshot.chunks)
    dense = _parent_ranking(dense_scores, everything, snapshot.chunks)
    fused = nsmallest(K, _fuse(lexical, dense).items(), key=lambda kv: (-kv[1][1], kv[1][0]))
    result = retriever.search(text, mode="hybrid", top_k=K)
    if result.fallback_reason or result.mode != "hybrid":
        raise RuntimeError(f"向量检索回退 {result.fallback_reason}")
    return {
        "dense": list(islice(dense, K)), "bm25": list(islice(lexical, K)), "hybrid": [key for key, _ in fused],
        "pipeline": [hit.parent.parent_id for hit in result.hits],
        "note": {"strategy": result.strategy, "unmatched": result.query.unmatched_declared_system,
                 "alarm_codes": list(result.query.alarm_codes), "models": list(result.query.equipment_models)},
    }


def rank(data, work, out, workers="8"):
    from industrial_rag.index.bm25 import BM25
    from industrial_rag.index.embedder import ModelIdentity
    from industrial_rag.index.store import IndexSnapshot
    from industrial_rag.retrieval.hybrid import HybridRetriever
    work, out, started, clock = Path(work), Path(out), now(), time.perf_counter()
    if (out / "run.json").exists():
        raise SystemExit("正式结果已存在，方案规定只运行一次")
    meta = json.loads((work / "embed.json").read_text())
    if meta["corpus_sha256"] != digest(Path(data) / "corpus.jsonl"):
        raise SystemExit("向量与文本不是同一份数据")
    parents, chunks, _ = records(data)
    asks = rows(Path(data) / "queries.jsonl")
    with (work / "bm25.pkl").open("rb") as handle:
        lengths, postings = pickle.load(handle)
    queries = np.load(work / "queries.npy")
    identity = ModelIdentity(meta["model"], meta["digest"], meta["dimension"])
    snapshot = IndexSnapshot(parents, chunks, BM25(lengths, postings), np.load(work / "vectors.npy"),
                             {"embedding_model": meta["model"], "embedding_digest": meta["digest"],
                              "embedding_dimension": meta["dimension"]},
                             {key: (i,) for i, key in enumerate(parents)})
    known = {q["text"]: v for q, v in zip(asks, queries, strict=True)}
    STATE.update(snapshot=snapshot, queries=queries, rows=np.arange(len(chunks), dtype=np.intp),
                 retriever=HybridRetriever(snapshot, Recorded(identity, known)))
    STATE["retriever"].search(asks[0]["text"], mode="hybrid", top_k=K)
    STATE["retriever"]._parents_by_model  # 型号表只算一次，由子进程共享
    STATE["retriever"].embedder.close()
    print(f"索引就绪 {time.perf_counter() - clock:.0f}s", flush=True)
    results = []
    with get_context("fork").Pool(int(workers)) as pool:
        for result in pool.imap(answer, enumerate(q["text"] for q in asks), chunksize=5):
            results.append(result)
            if len(results) % 400 == 0:
                print(f"{len(results)}/{len(asks)} {time.perf_counter() - clock:.0f}s", flush=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        # 分数列只表示名次。融合分数会并列，通用工具遇到并列会按编号重排。
        with (out / "runs" / f"{system}.trec").open("w", encoding="utf-8") as handle:
            for ask, result in zip(asks, results, strict=True):
                for place, key in enumerate(result[system], 1):
                    handle.write(f"{ask['id']} Q0 {key} {place} {K + 1 - place} {system}\n")
    write_json(out / "pipeline-notes.json", {a["id"]: r["note"] | {"returned": len(r["pipeline"])}
                                             for a, r in zip(asks, results, strict=True)
                                             if len(r["pipeline"]) < K or r["note"]["strategy"] != "ranked"
                                             or r["note"]["models"]})
    write_json(out / "run.json", {
        "started": started, "finished": now(), "seconds": round(time.perf_counter() - clock, 1),
        "protocol_sha256": digest(Path(__file__).with_name("PROTOCOL.md")), "script_sha256": digest(__file__),
        "project_code_sha256": code_version(), "python": sys.version.split()[0], "numpy": np.__version__,
        "embedding": {k: meta[k] for k in ("model", "digest", "ollama", "char_limit", "over_limit", "seconds",
                                           "corpus_sha256", "queries_sha256")} | {"shortened": len(meta["shortened"])},
        "runs_sha256": {s: digest(out / "runs" / f"{s}.trec") for s in SYSTEMS},
    })
    print(f"完成 {time.perf_counter() - clock:.0f}s")


def measures(ranked, relevant):
    """单个问题的四项指标。相关性只有 0 和 1。"""
    hits = [i for i, key in enumerate(ranked[:K]) if key in relevant]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(K, len(relevant))))
    return (sum(1 / math.log2(i + 2) for i in hits) / ideal, len(hits) / len(relevant),
            1 / (hits[0] + 1) if hits else 0.0, float(any(i < 5 for i in hits)))


NAMES = ("ndcg@10", "recall@10", "mrr@10", "hit@5")


def load_qrels(path):
    relevant = defaultdict(set)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        query, key, value = line.split("\t")
        if int(value) > 0:
            relevant[query].add(key)
    return dict(relevant)


def load_run(path, known):
    ranked = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        query, _, key, place, _, _ = line.split()
        if query not in known or int(place) != len(ranked[query]) + 1 or key in ranked[query]:
            raise SystemExit(f"{path} 有未知问题、跳号或重复 {line}")
        ranked[query].append(key)
    return ranked


def evaluate(relevant, runs):
    order = sorted(relevant)
    table = {s: np.array([measures(run.get(q, ()), relevant[q]) for q in order]) for s, run in runs.items()}
    picks = np.random.default_rng(SEED).integers(0, len(order), size=(RESAMPLES, len(order)), dtype=np.int32)

    def interval(values):
        means = np.concatenate([values[part].mean(axis=1) for part in np.array_split(picks, 20)])
        return [round(100 * float(x), 2) for x in np.percentile(means, (2.5, 97.5))]

    report = {"queries": len(order), "systems": {}, "differences_ndcg@10": {}}
    for system, values in table.items():
        report["systems"][system] = {n: round(100 * float(values[:, i].mean()), 2) for i, n in enumerate(NAMES)} | {
            "ndcg@10_ci95": interval(values[:, 0]), "empty": sum(not runs[system].get(q) for q in order)}
    for left, right in (("hybrid", "dense"), ("hybrid", "bm25"), ("pipeline", "hybrid")):
        if left in table and right in table:
            gap = table[left][:, 0] - table[right][:, 0]
            report["differences_ndcg@10"][f"{left}-{right}"] = {
                "mean": round(100 * float(gap.mean()), 2), "ci95": interval(gap),
                "better": int((gap > 1e-12).sum()), "worse": int((gap < -1e-12).sum())}
    return report


def score(qrels, out, check=""):
    relevant, out = load_qrels(qrels), Path(out)
    runs = {s: load_run(out / "runs" / f"{s}.trec", relevant) for s in SYSTEMS}
    report = evaluate(relevant, runs) | {"published_ndcg@10": PUBLISHED, "qrels_sha256": digest(qrels)}
    path = out / "metrics.json"
    if check == "--check":
        if json.loads(path.read_text(encoding="utf-8")) != report:
            raise SystemExit("重新计分与已保存的 metrics.json 不一致")
        print("重新计分一致")
    else:
        write_json(path, report)
    for system, values in report["systems"].items():
        print(f"{system:9s}", "  ".join(f"{n} {values[n]:6.2f}" for n in NAMES),
              "  95% CI", values["ndcg@10_ci95"], " 空结果", values["empty"])
    for name, gap in report["differences_ndcg@10"].items():
        print(f"{name:16s} {gap['mean']:+.2f}  95% CI {gap['ci95']}  变好 {gap['better']} 变差 {gap['worse']}")


if __name__ == "__main__":
    {"embed": embed, "index": index, "rank": rank, "score": score}[sys.argv[1]](*sys.argv[2:])
