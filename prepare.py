"""把 mteb/DuRetrieval 与 mteb/T2Retrieval 的 parquet 文件转成 JSONL，并核对校验和与条数。

只用标准库。装了 pyarrow 的环境可以用它读同样的文件，结果应当相同。

    python prepare.py labels data                                只下载两份官方标注，约 1.5 MB，足够重新计分
    python prepare.py data/duretrieval-raw data/duretrieval      转换完整数据，需要先下载三个 parquet 文件
    python prepare.py data/t2retrieval-raw data/t2retrieval
"""
import hashlib
import json
import struct
import sys
import urllib.request
from multiprocessing import get_context
from pathlib import Path

FILES = ("corpus.parquet", "queries.parquet", "qrels.parquet")
DATASETS = {
    "mteb/DuRetrieval": {
        "folder": "duretrieval",
        "revision": "8d9b3d6a6a62b7fd2d4df0821d612366dc52d14e", "corpus": 100_001, "queries": 2_000,
        "sha256": ("dc60d5f9b5a642371c19602c94e79b4a6df2e1a667b0642d0980f4e47f072df2",
                   "bfb7b9433ab3ccbb1f18d1ded6f6ce8f3988f2bf65f374735714a26ba09089ea",
                   "e310a25c8cfe7164fc4bed6e115dc9b43b02a8399c44e61ca28cadda93ae2ad4"),
    },
    "mteb/T2Retrieval": {
        "folder": "t2retrieval",
        "revision": "921dd3af6e78d1ae7ee0368aa8d7eaee02c8f08e", "corpus": 118_605, "queries": 22_812,
        "sha256": ("8f0400530c6ba664e580e2ae7bb5ed41a908b8abc17c3b3934f42cc65992ac1e",
                   "186b4d0a13cc4d8339eccfc6d465d1b2d4d1f6572defa8d39f3c8da3b66b0210",
                   "c4c6ffd715faf151e0832a26dfcf2d7ec1edc17d9620a9aa99e721cc2436d7d2"),
    },
}


def varint(buf, pos):
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def thrift(buf, pos, kind=12):
    """解析 Thrift compact 编码。结构体返回 {字段号: 值}。"""
    if kind in (1, 2):
        return kind == 1, pos
    if kind == 3:
        return struct.unpack_from("b", buf, pos)[0], pos + 1
    if kind in (4, 5, 6):
        raw, pos = varint(buf, pos)
        return (raw >> 1) ^ -(raw & 1), pos
    if kind == 7:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if kind == 8:
        size, pos = varint(buf, pos)
        return bytes(buf[pos:pos + size]), pos + size
    if kind in (9, 10):
        size, item = buf[pos] >> 4, buf[pos] & 15
        pos += 1
        if size == 15:
            size, pos = varint(buf, pos)
        out = []
        for _ in range(size):
            if item in (1, 2):
                out.append(buf[pos] == 1)
                pos += 1
            else:
                value, pos = thrift(buf, pos, item)
                out.append(value)
        return out, pos
    if kind == 11:
        size, pos = varint(buf, pos)
        out = {}
        if size:
            kinds = buf[pos]
            pos += 1
            for _ in range(size):
                key, pos = thrift(buf, pos, kinds >> 4)
                out[key], pos = thrift(buf, pos, kinds & 15)
        return out, pos
    if kind == 12:
        out, field = {}, 0
        while buf[pos]:
            delta, item = buf[pos] >> 4, buf[pos] & 15
            pos += 1
            if delta:
                field += delta
            else:
                raw, pos = varint(buf, pos)
                field = (raw >> 1) ^ -(raw & 1)
            out[field], pos = thrift(buf, pos, item)
        return out, pos + 1
    raise ValueError(f"未知的 Thrift 类型 {kind}")


def unsnappy(buf):
    size, pos = varint(buf, 0)
    out, end = bytearray(), len(buf)
    while pos < end:
        tag = buf[pos]
        pos += 1
        if not tag & 3:
            length = (tag >> 2) + 1
            if length > 60:
                extra = length - 60
                length = int.from_bytes(buf[pos:pos + extra], "little") + 1
                pos += extra
            out += buf[pos:pos + length]
            pos += length
            continue
        if tag & 3 == 1:
            length, offset = ((tag >> 2) & 7) + 4, (tag >> 5) << 8 | buf[pos]
            pos += 1
        else:
            width = 2 if tag & 3 == 2 else 4
            length, offset = (tag >> 2) + 1, int.from_bytes(buf[pos:pos + width], "little")
            pos += width
        start = len(out) - offset
        if start < 0 or not offset:
            raise ValueError("Snappy 数据损坏")
        if offset >= length:
            out += out[start:start + length]
        else:
            piece = bytes(out[start:])
            out += (piece * (length // offset + 1))[:length]
    if len(out) != size:
        raise ValueError("Snappy 解压长度不符")
    return bytes(out)


def hybrid_runs(buf, pos, width, count):
    """RLE 与位打包混合编码。"""
    out, step = [], (width + 7) // 8
    while len(out) < count:
        head, pos = varint(buf, pos)
        if head & 1:
            size = (head >> 1) * width
            bits = int.from_bytes(buf[pos:pos + size], "little")
            pos += size
            mask = (1 << width) - 1
            for _ in range((head >> 1) * 8):
                out.append(bits & mask)
                bits >>= width
        else:
            out += [int.from_bytes(buf[pos:pos + step], "little")] * (head >> 1)
            pos += step
    return out[:count]


def plain(buf, pos, kind, count):
    if kind == 6:
        out = []
        for _ in range(count):
            size = int.from_bytes(buf[pos:pos + 4], "little")
            out.append(buf[pos + 4:pos + 4 + size].decode("utf-8"))
            pos += 4 + size
        return out
    code, width = {1: ("i", 4), 2: ("q", 8), 4: ("f", 4), 5: ("d", 8)}[kind]
    return list(struct.unpack_from(f"<{count}{code}", buf, pos)) if count else []


def column(job):
    path, meta, optional = job
    kind, codec, total = meta[1], meta[4], meta[5]
    start = min(p for p in (meta.get(11), meta[9]) if p)
    with open(path, "rb") as handle:
        handle.seek(start)
        buf = handle.read(meta[7])
    pos, words, out = 0, [], []
    while len(out) < total:
        head, pos = thrift(buf, pos)
        page = buf[pos:pos + head[3]]
        pos += head[3]
        if head[1] == 3:
            raise ValueError("未实现 DATA_PAGE_V2")
        if codec == 1:
            page = unsnappy(page)
        elif codec:
            raise ValueError(f"未实现压缩格式 {codec}")
        if len(page) != head[2]:
            raise ValueError("页长度不符")
        if head[1] == 2:
            words = plain(page, 0, kind, head[7][1])
            continue
        count, encoding, at = head[5][1], head[5][2], 0
        present = [1] * count
        if optional:
            size = int.from_bytes(page[:4], "little")
            present = hybrid_runs(page, 4, 1, count)
            at = 4 + size
        filled = sum(present)
        if encoding == 0:
            values = plain(page, at, kind, filled)
        elif encoding in (2, 8):
            values = [words[i] for i in hybrid_runs(page, at + 1, page[at], filled)] if filled else []
        else:
            raise ValueError(f"未实现编码 {encoding}")
        it = iter(values)
        out += [next(it) if p else None for p in present]
    return out


def read(path):
    blob = Path(path).read_bytes()
    if blob[:4] != b"PAR1" or blob[-4:] != b"PAR1":
        raise ValueError(f"{path} 不是 parquet 文件")
    size = int.from_bytes(blob[-8:-4], "little")
    meta, _ = thrift(blob[-8 - size:-8], 0)
    leaves = [s for s in meta[2] if 1 in s]
    names = [s[4].decode() for s in leaves]
    jobs = [(str(path), chunk[3], leaf.get(3) == 1)
            for group in meta[4] for chunk, leaf in zip(group[1], leaves, strict=True)]
    if len(blob) < 5_000_000:
        parts = list(map(column, jobs))
    else:
        with get_context("fork").Pool(min(8, len(jobs))) as pool:
            parts = pool.map(column, jobs, chunksize=1)
    data = {name: [] for name in names}
    for i, part in enumerate(parts):
        data[names[i % len(names)]] += part
    if any(len(v) != meta[3] for v in data.values()):
        raise ValueError("行数与文件记录不符")
    return data


def write_labels(path, qrels):
    rows = list(zip(qrels["query-id"], qrels["corpus-id"], map(int, qrels["score"]), strict=True))
    with path.open("w", encoding="utf-8") as f:
        f.writelines(f"{q}\t{d}\t{s}\n" for q, d, s in rows)
    return rows


def labels(out):
    """下载固定版本的官方标注，核对校验和后转成 TSV。"""
    for name, info in DATASETS.items():
        url = f"https://huggingface.co/datasets/{name}/resolve/{info['revision']}/data/dev-00000-of-00001.parquet"
        with urllib.request.urlopen(url, timeout=60) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != info["sha256"][2]:
            raise SystemExit(f"{name} 的标注与登记的校验和不符")
        folder = Path(out) / info["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "qrels.parquet").write_bytes(blob)
        rows = write_labels(folder / "qrels.tsv", read(folder / "qrels.parquet"))
        print(name, info["revision"], "标注", len(rows))


def main(raw, out):
    raw, out = Path(raw), Path(out)
    found = tuple(hashlib.sha256((raw / name).read_bytes()).hexdigest() for name in FILES)
    name, expected = next(((n, d) for n, d in DATASETS.items() if d["sha256"] == found), (None, None))
    if name is None:
        raise SystemExit("校验和与已登记的数据集版本都不符")
    print(name, expected["revision"])
    corpus, queries, qrels = (read(raw / f"{n}.parquet") for n in ("corpus", "queries", "qrels"))
    print("字段", {"corpus": list(corpus), "queries": list(queries), "qrels": list(qrels)})
    cid, qid = ("_id" if "_id" in d else "id" for d in (corpus, queries))
    docs = {k: {"id": k, "title": t or "", "text": x} for k, t, x in
            zip(corpus[cid], corpus.get("title") or [""] * len(corpus[cid]), corpus["text"], strict=True)}
    asks = dict(zip(queries[qid], queries["text"], strict=True))
    if (len(corpus[cid]), len(queries[qid])) != (expected["corpus"], expected["queries"]):
        raise SystemExit("条数与官方页面不符")
    if len(docs) != expected["corpus"] or len(asks) != expected["queries"]:
        raise SystemExit("存在重复编号")
    if set(qrels["query-id"]) != asks.keys() or not set(qrels["corpus-id"]) <= docs.keys():
        raise SystemExit("标注引用了不存在的编号，或有问题缺少标注")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in docs.values())
    with (out / "queries.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": k, "text": v}, ensure_ascii=False) + "\n" for k, v in asks.items())
    rows = write_labels(out / "qrels.tsv", qrels)
    print(f"文本 {len(docs)}，问题 {len(asks)}，标注 {len(rows)}")


if __name__ == "__main__":
    labels(sys.argv[2]) if sys.argv[1] == "labels" else main(*sys.argv[1:])
