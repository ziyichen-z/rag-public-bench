"""两路父文档倒数排名融合，标识符查询可恢复等权。"""

import re
from typing import NamedTuple
from unicodedata import normalize


K = 60


class Rule(NamedTuple):
    bm25: float  # BM25 占总票数的比例
    gap: int = 0  # 余弦差折算成的名次
    guard: str | None = None  # 触发等权保护的标识符类型


EQUAL = Rule(0.5)
DEFAULT = Rule(bm25=0.15, gap=300, guard="code")

# 从宽到窄分别保护任意数字、字母数字混排的型号和有明显格式标记的代码。
_CODE = (
    r"[A-Z]{2,}|[A-Z][0-9]|[0-9][A-Z]"
    r"|[A-Za-z][0-9]*[._/-][A-Za-z0-9]|[0-9][._/-][A-Za-z]"
    r"|0[xX][0-9a-fA-F]+|#\s*[0-9]|[0-9]\s*#|(?<!\S)[0-9]+(?!\S)"
)
GUARDS = {
    "id": re.compile(r"[0-9]|[A-Z]{2,}|[A-Za-z][._/-][A-Za-z]"),
    "mixed": re.compile(_CODE + r"|[A-Za-z][0-9]|[0-9][A-Za-z]"),
    "code": re.compile(_CODE),
}


def has_identifier(query, guard="id"):
    """先统一全角和半角，再按指定的通用格式识别标识符。"""
    return GUARDS[guard].search(normalize("NFKC", query)) is not None


def fuse(lexical, dense, query, *, rule=DEFAULT):
    """按输入顺序计名次。两路第一名的票数之和固定为 2 / 61。"""
    if not dense or (rule.guard and has_identifier(query, rule.guard)):
        rule = EQUAL
    sparse_vote = 2.0 * rule.bm25
    dense_vote = 2.0 - sparse_vote
    gap = rule.gap
    best = float(next(iter(dense.values()))[1]) if gap else 0.0
    result = {
        key: (row, sparse_vote / (K + rank))
        for rank, (key, (row, _)) in enumerate(lexical.items(), 1)
    }
    for rank, (key, (row, cosine)) in enumerate(dense.items(), 1):
        denominator = K + rank
        if gap:
            denominator += gap * (best - float(cosine))
        contribution = dense_vote / denominator
        prior = result.get(key)
        if prior is not None:
            other, weight = prior
            if weight > contribution or (weight == contribution and other < row):
                row = other
            contribution += weight
        result[key] = row, contribution
    return result
