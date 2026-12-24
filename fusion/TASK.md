# 任务：修复混合检索的融合方式

项目的混合检索把 BM25 和 BGE-M3 向量两路名次做等权倒数排名融合（k = 60），代码是 `src/industrial_rag/retrieval/hybrid.py` 的 `_fuse`。在公开的通用网页问答上，它明显低于只用向量，因为较弱的 BM25 和较强的向量有同样的发言权。请设计、实现并选定一种更好的融合，使混合检索不低于纯向量，同时保住关键词对报警号、信号名等精确内容的作用。

完整规则在 `../FUSION_PROTOCOL.md`，请先读。它与本文冲突时以它为准。

## 分两步进行

**第一步，现在做。** T2 候选表还在生成，大约半小时后才有。先完成代码、测试和候选清单，用你自己造的小数据验证，再用数控开发题排除会退步的方案。做完就停下，简短说明进度。

**第二步，收到通知后做。** 在候选表上跑完整比较，按规则选定一个方案，把参数冻结在 `fusion.py` 里。

## 只能写当前目录，要交付四个文件

1. `fusion.py`，包含 `fuse(lexical, dense, query)`。
   - `lexical` 和 `dense` 都是按名次排好的字典 `{parent_id: (row, 原始分数)}`，第一项名次为 1。`lexical` 只含 BM25 分数大于 0 的记录，精确报警查询时也可能含 0 分记录。任何一路都可能为空。
   - 返回 `{parent_id: (row, score)}`，覆盖两路的并集。调用方按 `(-score, row)` 排序取前 K 条。
   - `row` 取贡献较大一路的子块行号，贡献相同时取较小的行号，与现有 `_fuse` 一致。
   - 只用标准库，结果确定，不读文件，不联网。单次调用在两路各 10 万条时不超过现有 `_fuse` 耗时的 1.5 倍。
   - 调用方会在融合分数上另加 `1 / (60 + 1)`，表示“一次第一名的投票”。请让分数量级与此相容，即两路都排第一时总分仍约为 `2 / 61`。
   - 最多两个需要调的参数。可以根据问题本身的通用特征调整权重，例如是否含编号或型号，但不得针对具体题目、厂商名或数据集写特例。
2. `tune.py`，读取候选表，比较你列出的全部方案，把每个方案的参数和分数都写进 `candidates.json`，不能只写最好的。必须包含两个基准：现有等权融合、纯向量。
3. `test_fusion.py`，用 `unittest`。至少覆盖空输入、并列、只在一路出现的记录、确定性，以及 `tune.py` 的向量化计算与 `fuse` 逐条计算在抽样题上得出相同的前十名。
4. `NOTES.md`，一页以内，中文。写清试了哪些方案、为什么选它、已知弱点，以及移植到 `_fuse` 时要改哪些地方。

## 可用的数据

候选表在 `../data/fusion/t2.npz`，第二步才有。题目原文是 `../data/fusion/t2-queries.json`，顺序与候选表一致。第 `i` 题的候选是 `offsets[i]` 到 `offsets[i+1]`。

| 数组 | 含义 |
|---|---|
| `row` | 文本行号，也是并列时的最终依据 |
| `dense_rank`、`dense_score` | 向量路的真实名次（从 1 起）和余弦相似度，每行都有 |
| `bm25_rank`、`bm25_score` | BM25 路的真实名次和分数。没有匹配时名次为 0，表示不在 `lexical` 里 |
| `label` | 是否为相关文本 |
| `relevant` | 每题相关文本总数，用于计算理想 DCG，可能大于候选表里的数量 |

候选表是两路各自前 200 名的并集。nDCG@10 按二元相关性计算，折扣为 `1 / log2(名次 + 1)`，理想值取 `min(10, relevant)` 条，对所有题取平均。

数控退步检查，用时约 40 秒，不需要模型服务：

```bash
cd <项目根目录>
PYTHONHASHSEED=0 .venv/bin/python -B public-bench/cnc_check.py check public-bench/fusion/fusion.py public-bench/fusion/cnc.json
```

## 不能碰

- 不读 `public-bench/data/` 下除 `fusion/` 以外的任何内容，不读 `public-bench/results/` 和 `public-bench/README.md`。它们含检验数据或检验结果。
- 不读 `eval/p1/holdout.jsonl`、`eval/round7_forward.jsonl`、`data/r7/`、`docs/evidence/`。
- 不修改当前目录以外的任何文件，不改项目主代码，不提交 Git，不联网，不启动或调用 Ollama，不使用 GPU。
- 数控开发题只用来判断有没有退步。不要为了让某一题通过而加规则。

Python 用 `<项目根目录>/.venv/bin/python`，已有 numpy，没有 pytest 以外的测试工具时用 `unittest`。

如果没有任何方案能明显胜过纯向量，请直接说明，不要勉强挑一个。
