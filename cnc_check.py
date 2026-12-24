"""用项目公开的数控开发题检查融合函数会不会让原有结果退步。

    python -B cnc_check.py record              记录问题向量，需要 Ollama，只需一次
    python -B cnc_check.py check fusion.py     与现有融合对比，不需要模型服务

融合函数的约定：fuse(lexical, dense, query) -> {parent_id: (row, score)}
lexical 与 dense 都是按名次排好的字典 {parent_id: (row, 原始分数)}，query 是用户原话。
题目是反复用过的公开开发题，结果只能说明有没有退步。
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SAVED = HERE / "data" / "fusion" / "cnc-queries.npz"
SUITES = ("p0", "dev", "gate_quote", "recall", "support", "generalization", "dev6", "diag6",
          "review", "growth", "challenge", "probe", "transfer")


class Listener:
    """只收集检索时要算向量的文本。文本在算向量之前就已确定，与返回什么向量无关。"""

    def __init__(self, live, dimension):
        self.live, self.model, self.texts = live, live.model, {}
        self.blank = np.full(dimension, dimension ** -0.5, np.float32)

    def identity(self):
        return self.live.identity()

    def embed(self, texts):
        self.texts.update(dict.fromkeys(texts))
        return np.stack([self.blank] * len(texts))


class Replay:
    model = "bge-m3:latest"

    def __init__(self, meta, texts, vectors):
        from industrial_rag.index.embedder import ModelIdentity
        self._identity = ModelIdentity(meta["embedding_model"], meta.get("embedding_digest"), meta["embedding_dimension"])
        self._vectors = dict(zip(texts, vectors, strict=True))

    def identity(self):
        return self._identity

    def embed(self, texts):
        return np.stack([self._vectors[t] for t in texts])


def load():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from eval.round7 import bank
    from industrial_rag.config import Config
    from industrial_rag.retrieval.hybrid import HybridRetriever
    url = os.environ.get("INDUSTRIAL_RAG_OLLAMA_URL", "http://127.0.0.1:11435")
    retriever = HybridRetriever.open(Config(index_dir=Path("data/index-expanded"), vectors_enabled=True, ollama_url=url))
    cases = [dict(id=f"{name}:{case['id']}", query=case["query"], targets=sorted({f[0] for f in case["facts"]}))
             for name in SUITES for case in bank(name, retriever.index)]
    return retriever, cases


def measure(retriever, cases, fuse=None):
    """按真实流程检索并筛选证据，不生成回答。fuse 为空时用项目现有的融合。"""
    from industrial_rag.qa.pipeline import IndustrialQAPipeline
    from industrial_rag.retrieval import hybrid
    original, current, rows = hybrid._fuse, {}, {}
    if fuse is not None:
        hybrid._fuse = lambda lexical, dense: fuse(lexical, dense, current["query"])
    try:
        pipeline = IndustrialQAPipeline(retriever)
        for case in cases:
            current["query"] = case["query"]
            result = pipeline.ask(case["query"], mode="hybrid", top_k=5, no_llm=True)
            if result.retrieval.fallback_reason:
                raise RuntimeError(f"{case['id']} 检索回退 {result.retrieval.fallback_reason}")
            raw = [hit.parent.parent_id for hit in result.retrieval.hits]
            kept = [item.parent.parent_id for item in result.evidence]
            targets = set(case["targets"])
            first = next((i for i, key in enumerate(raw, 1) if key in targets), 0)
            rows[case["id"]] = dict(positive=bool(targets), top5=targets <= set(raw), kept=targets <= set(kept),
                                    extra=len(set(kept) - targets), refused=not kept, mrr=1 / first if first else 0.0)
    finally:
        hybrid._fuse = original
    return rows


def summary(rows):
    positive = [r for r in rows.values() if r["positive"]]
    negative = [r for r in rows.values() if not r["positive"]]
    return dict(positive=len(positive), top5=sum(r["top5"] for r in positive), kept=sum(r["kept"] for r in positive),
                extra_kept=sum(r["extra"] > 0 for r in positive), mrr=round(sum(r["mrr"] for r in positive) / len(positive), 4),
                negative=len(negative), refused=sum(r["refused"] for r in negative))


def record():
    retriever, cases = load()
    live = retriever.embedder
    retriever.embedder = listener = Listener(live, retriever.index.meta["embedding_dimension"])
    measure(retriever, cases)
    texts = list(listener.texts)
    vectors = np.vstack([live.embed(texts[i:i + 64]) for i in range(0, len(texts), 64)])
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SAVED, texts=np.array(texts), vectors=vectors)
    print("题数", len(cases), "已记录问题向量", len(texts))


def check(path, out=None):
    spec = importlib.util.spec_from_file_location("fusion_candidate", Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = Path(out).resolve() if out else None
    data = np.load(SAVED)
    retriever, cases = load()
    retriever.embedder = Replay(retriever.index.meta, data["texts"].tolist(), data["vectors"])
    old, new = measure(retriever, cases), measure(retriever, cases, module.fuse)
    report = {"before": summary(old), "after": summary(new)}
    for name in ("top5", "kept"):
        report[f"{name}_lost"] = [k for k in old if old[k]["positive"] and old[k][name] and not new[k][name]]
        report[f"{name}_gained"] = [k for k in old if old[k]["positive"] and new[k][name] and not old[k][name]]
    report["refusal_lost"] = [k for k in old if not old[k]["positive"] and old[k]["refused"] and not new[k]["refused"]]
    before, after = report["before"], report["after"]
    report["passed"] = all(after[k] >= before[k] for k in ("top5", "kept", "refused"))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return report


if __name__ == "__main__":
    {"record": record, "check": check}[sys.argv[1]](*sys.argv[2:])
