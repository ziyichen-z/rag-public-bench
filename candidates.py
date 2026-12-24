"""把两路全量排名压缩成候选表，供调融合方式使用。

    OPENBLAS_NUM_THREADS=1 python -I candidates.py data/t2retrieval data/work-t2 可见目录 保留目录

每题保留两路各自前 200 名的并集，并记下每段文本在两路里的真实名次。
问题按固定种子随机分成两半，分别写入两个目录。
"""
import json
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

DEPTH = 200
SEED = 20261223
STATE = {}


def ranks(scores, rows):
    """分数从高到低，同分按行号，名次从 1 起。与项目的排序规则一致。"""
    order = rows[np.argsort(-scores[rows], kind="stable")]
    place = np.zeros(len(scores), np.int32)
    place[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return order[:DEPTH], place


def block(numbers):
    bm25, vectors, queries, asks = (STATE[k] for k in ("bm25", "vectors", "queries", "asks"))
    everything = np.arange(len(vectors))
    cosine = vectors @ queries[numbers].T
    out = []
    for column, number in enumerate(numbers):
        dense, lexical = cosine[:, column], bm25.score(asks[number]["text"])
        top_dense, place_dense = ranks(dense, everything)
        top_lexical, place_lexical = ranks(lexical, everything[lexical > 0])
        rows = np.union1d(top_dense, top_lexical)
        out.append((number, rows.astype(np.int32), place_dense[rows], dense[rows].astype(np.float32),
                    place_lexical[rows], lexical[rows].astype(np.float32)))
    return out


def main(data, work, visible, held):
    from industrial_rag.index.bm25 import BM25
    data, work, clock = Path(data), Path(work), time.perf_counter()
    asks = [json.loads(line) for line in open(data / "queries.jsonl", encoding="utf-8")]
    where = {json.loads(line)["id"]: i for i, line in enumerate(open(data / "corpus.jsonl", encoding="utf-8"))}
    relevant = {}
    for line in open(data / "qrels.tsv", encoding="utf-8"):
        query, key, value = line.rstrip("\n").split("\t")
        if int(value) > 0:
            relevant.setdefault(query, set()).add(where[key])
    with (work / "bm25.pkl").open("rb") as handle:
        STATE["bm25"] = BM25(*pickle.load(handle))
    STATE.update(vectors=np.load(work / "vectors.npy"), queries=np.load(work / "queries.npy"), asks=asks)
    shuffled = np.random.default_rng(SEED).permutation(len(asks))
    half = np.zeros(len(asks), bool)
    half[shuffled[:len(asks) // 2]] = True
    parts = [part for part in np.array_split(np.arange(len(asks)), max(1, len(asks) // 32))]
    with get_context("fork").Pool(12) as pool:
        table = {row[0]: row[1:] for rows in pool.imap_unordered(block, parts) for row in rows}
    for folder, chosen in ((visible, np.flatnonzero(half)), (held, np.flatnonzero(~half))):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        columns = [table[i] for i in chosen]
        truth = [relevant[asks[i]["id"]] for i in chosen]
        np.savez(folder / "t2.npz", number=chosen, offsets=np.cumsum([0] + [len(c[0]) for c in columns]),
                 row=np.concatenate([c[0] for c in columns]),
                 dense_rank=np.concatenate([c[1] for c in columns]),
                 dense_score=np.concatenate([c[2] for c in columns]),
                 bm25_rank=np.concatenate([c[3] for c in columns]),
                 bm25_score=np.concatenate([c[4] for c in columns]),
                 label=np.concatenate([np.isin(c[0], list(t)) for c, t in zip(columns, truth, strict=True)]),
                 relevant=np.array([len(t) for t in truth], np.int32))
        (folder / "t2-queries.json").write_text(json.dumps([asks[i]["text"] for i in chosen], ensure_ascii=False),
                                                encoding="utf-8")
        print(folder, "题数", len(chosen), "候选行", sum(len(c[0]) for c in columns))
    print(f"完成 {time.perf_counter() - clock:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
