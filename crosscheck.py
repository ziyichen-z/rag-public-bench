"""用通用工具 pytrec_eval 重新计分，与公布的 metrics.json 对比。

    pip install pytrec-eval-terrier
    python crosscheck.py

先运行 python prepare.py labels data 下载官方标注。
"""
import gzip
import json
from pathlib import Path

import pytrec_eval

MEASURES = {"ndcg@10": "ndcg_cut_10", "recall@10": "recall_10", "mrr@10": "recip_rank"}
# 结果目录、对照组排序所在目录、官方标注、排序文件的后缀
JOBS = (
    ("results", "results", "data/duretrieval/qrels.tsv", ".trec"),
    ("results/fusion/duretrieval", "results/fusion/duretrieval", "data/duretrieval/qrels.tsv", ".trec.gz"),
    ("results/fusion/t2-held", "results/fusion/t2-held", "data/t2retrieval/qrels.tsv", ".trec.gz"),
    ("results/fusion_v3/duretrieval", "results/fusion/duretrieval", "data/duretrieval/qrels.tsv", ".trec.gz"),
    ("results/fusion_v3/t2-held", "results/fusion/t2-held", "data/t2retrieval/qrels.tsv", ".trec.gz"),
)


def read_run(path):
    run = {}
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            query, _, key, _, value, _ = line.split()
            run.setdefault(query, {})[key] = float(value)
    return run


def main():
    failed = False
    for folder, reference, labels, suffix in JOBS:
        folder, qrels = Path(folder), {}
        for line in Path(labels).read_text(encoding="utf-8").splitlines():
            query, key, value = line.split("\t")
            qrels.setdefault(query, {})[key] = int(value)
        published = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["systems"]
        runs = {}
        for system in published:
            own = folder / "runs" / f"{system}{suffix}"
            runs[system] = read_run(own if own.exists() else Path(reference) / "runs" / own.name)
        # dense 对每题都有结果，它的题目就是全部题目。其他配置缺的题按 0 分计。
        questions = set(runs["dense"])
        judge = pytrec_eval.RelevanceEvaluator({q: qrels[q] for q in questions}, {"ndcg_cut.10", "recall.10", "recip_rank"})
        print(f"{folder}，{len(questions)} 题")
        for system, run in runs.items():
            scores = judge.evaluate(run)
            for ours, theirs in MEASURES.items():
                value = 100 * sum(row[theirs] for row in scores.values()) / len(questions)
                same = abs(value - published[system][ours]) < 0.0051
                failed |= not same
                print(f"  {system:9s}{ours:10s} pytrec_eval {value:7.3f}  公布 {published[system][ours]:6.2f}  {'一致' if same else '不一致'}")
    if failed:
        raise SystemExit("有分数与公布的不一致")


if __name__ == "__main__":
    main()
