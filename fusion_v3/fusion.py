"""分数融合，再核对问题里的字词是否真的出现在候选原文里。只用标准库。"""

from heapq import nsmallest
from itertools import chain, islice
from math import log
import re
from unicodedata import normalize

K = 60
BM25 = 0.008  # 每 1 分 BM25 折合的余弦增量
COVER = 0.25  # 字词全部出现时折合的余弦增量
POOL, DEPTH = 200, 50  # 从两路各前 200 名里取融合后的前 50 条核对原文

_ASK = re.compile(
    "为什么|是什么|什么|怎么样|怎么办|怎么|怎样|如何|多少|哪些|哪个|哪里|哪|吗|呢|呀|啊|"
    "请问|能不能|可不可以|是不是|有没有|好不好"
)
_RUN = re.compile(r"[\u3400-\u9fff]+|[0-9a-z]+(?:[._/#-][0-9a-z]+)*")


def clean(text):
    return normalize("NFKC", text).lower()


def units(query):
    """去掉疑问词后，把中文拆成相邻两字，英文、数字和型号保持完整。"""
    query = clean(query)
    found = {}
    for run in _RUN.findall(_ASK.sub(" ", query)) or _RUN.findall(query):
        pieces = [run] if run.isascii() or len(run) == 1 else (run[i:i + 2] for i in range(len(run) - 1))
        found.update(dict.fromkeys(pieces))
    return list(found)


def appears(unit, text):
    if not unit.isascii():
        return unit in text
    start = text.find(unit)
    while start >= 0:
        end = start + len(unit)
        before, after = text[start - 1:start], text[end:end + 1]
        if not (before.isascii() and before.isalnum()) and not (after.isascii() and after.isalnum()):
            return True
        start = text.find(unit, start + 1)
    return False


def coverage(parts, texts):
    """每段原文覆盖了多少问题字词，在这批候选里越少见的字词权重越大。"""
    total, scores = 0.0, [0.0] * len(texts)
    for part in parts:
        seen = [appears(part, text) for text in texts]
        weight = log(1 + len(texts) / (sum(seen) + 0.5))
        total += weight
        for i, hit in enumerate(seen):
            if hit:
                scores[i] += weight
    return [score / total for score in scores] if total else scores


def fuse(lexical, dense, query, text=None, *, bm25=BM25, cover=COVER):
    """两路都是按名次排好的 {parent_id: (row, 原始分数)}。text(parent_id, row) 返回候选原文。

    得分是 1 + 余弦 + (1 - 最高余弦) × (bm25 × BM25 分数 + cover × 字词覆盖)。
    向量越有把握，关键词的影响越小。没有提供 text 时只做分数融合。
    """
    peak = float(next(iter(lexical.values()))[1]) if lexical else 0.0
    best = float(next(iter(dense.values()))[1]) if dense else 0.0
    doubt = max(0.0, 1.0 - best)
    parts = units(query) if text is not None and cover else []
    # 各项都取最高时总分为 2 / 61，与检索器另加的 1 / 61 保持同一量级。
    total = (1.0 + best if dense else 0.0) + doubt * (bm25 * peak + (cover if parts else 0.0))
    scale = 2.0 / (K + 1) / total if total else 0.0
    sparse = scale * doubt * bm25
    result = {key: (row, sparse * float(score)) for key, (row, score) in lexical.items()}
    for key, (row, cosine) in dense.items():
        vote = scale * (1.0 + float(cosine))
        prior = result.get(key)
        if prior is not None:
            if prior[1] > vote or (prior[1] == vote and prior[0] < row):
                row = prior[0]
            vote += prior[1]
        result[key] = row, vote
    if parts and result:
        pool = dict.fromkeys(chain(islice(lexical, POOL), islice(dense, POOL)))
        top = nsmallest(DEPTH, pool, key=lambda key: (-result[key][1], result[key][0]))
        found = coverage(parts, [clean(text(key, result[key][0])) for key in top])
        for key, share in zip(top, found, strict=True):
            row, vote = result[key]
            result[key] = row, vote + scale * doubt * cover * share
    return result
