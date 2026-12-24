"""连续融合两路原分。默认词法票与 BM25 分值、最高余弦距 1 的差成正比。"""

from math import sqrt
from typing import NamedTuple

K = 60


class Rule(NamedTuple):
    method: str
    weight: float
    offset: float = 0.0  # 只供 margin_relative 的平滑对照使用


DEFAULT = Rule("margin", weight=0.009)


def coefficient(rule, b, c):
    """b 是非零 BM25 峰值，c 是向量峰值。返回词法项系数。"""
    method, w = rule.method, rule.weight
    if method == "margin":
        return w * (1.0 - c)
    if method == "raw":
        return w
    if method == "relative" or method == "quadratic":
        return w / b
    if method == "root":
        return w / sqrt(b)
    if method == "squared":
        return w / (b * b)
    if method == "margin_root":
        return w * (1.0 - c) / sqrt(b)
    if method == "margin_relative":
        return w * (1.0 - c) / (b + rule.offset)
    raise ValueError(method)


def fuse(lexical, dense, query, *, rule=DEFAULT):
    """query 仅用于兼容检索器。输入按分数降序，每个父文档每路一票。"""
    b = float(next(iter(lexical.values()))[1]) if lexical else 0.0
    c = float(next(iter(dense.values()))[1]) if dense else 0.0
    alpha = coefficient(rule, b, c) if b else 0.0
    square = rule.method in ("squared", "quadratic")
    # 两路同为第一时共两票。共享缩放因子，保留两路贡献的相对大小。
    total = (1.0 + c if dense else 0.0) + alpha * (b * b if square else b)
    scale = (2.0 / (K + 1)) / total if total else 0.0
    sparse = scale * alpha
    if square:
        result = {key: (row, sparse * (float(s) * float(s))) for key, (row, s) in lexical.items()}
    else:
        result = {key: (row, sparse * float(s)) for key, (row, s) in lexical.items()}
    for key, (row, cosine) in dense.items():
        contribution = scale * (1.0 + float(cosine))
        prior = result.get(key)
        if prior is not None:
            other, vote = prior
            if vote > contribution or (vote == contribution and other < row):
                row = other
            contribution += vote
        result[key] = row, contribution
    return result
