# 工业维修 RAG：检索模块的公开评测

这里是一个工业维修问答项目的混合检索（BM25 + BGE-M3 向量）在两个公开中文数据集上的成绩。逐题排序全部公开，任何人都能用官方标注重新计分，不需要显卡。

**English summary.** Public benchmark of the hybrid retriever (BM25 + BGE-M3) from an industrial-maintenance RAG project. The original equal-weight fusion scored below dense-only retrieval. A reweighted fusion, tuned on one half of T2Retrieval, reached nDCG@10 82.90 on the 11,406 held-out questions, against 81.22 for dense-only and 77.58 for the original fusion. On DuRetrieval it recovered from 75.27 to 83.97, statistically level with dense-only at 84.04, but it narrowly missed the pre-set "not below dense-only" criterion. Every ranking is included and can be rescored against the official labels.

## 结果

指标是 nDCG@10（百分制），衡量正确段落在前十条里排得多靠前。

| 数据 | 题数 | 只用向量 | 原有等权融合 | 新融合 | 新融合减纯向量（95% 区间） |
|---|---:|---:|---:|---:|---:|
| **T2Retrieval，没参与调参的一半** | 11,406 | 81.22 | 77.58 | **82.90** | +1.68（+1.54 到 +1.83） |
| DuRetrieval | 2,000 | 84.04 | 75.27 | **83.97** | −0.07（−0.35 到 +0.21） |

- **原有的等权融合比只用向量更差。** DuRetrieval 上低 8.77 分，T2Retrieval 上低 3.63 分。
- **新融合补回了绝大部分损失。** 比原有融合分别高 8.70 分和 5.32 分。
- **严格按事先写定的标准，三条过了两条。** 标准要求在两个数据集上都不低于纯向量。DuRetrieval 低 0.07 分，统计上打平，但仍记为没有通过。看到结果后没有再调参。第三条见“不能在这里复核的部分”。
- **评测程序经过校准。** BGE-M3 纯向量在 DuRetrieval 上的公开成绩是 84.03（[HyReC 论文表 1](https://arxiv.org/pdf/2506.21913)），这里跑出 84.04。

## 自己复核

需要 Python 3.12 或以上。只下载约 1.5 MB 的官方标注，就能从公开的逐题排序重新计算全部分数和区间：

```bash
git clone https://github.com/ziyichen-z/rag-public-bench
cd rag-public-bench
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python prepare.py labels data
python bench.py score data/duretrieval/qrels.tsv results --check
python bench_fusion.py score data/duretrieval/qrels.tsv results/fusion/duretrieval --check
python bench_fusion.py score data/t2retrieval/qrels.tsv results/fusion/t2-held --check
```

后三条命令都应输出“重新计分一致”。不想用这里的计分代码，可以改用通用工具：

```bash
pip install pytrec-eval-terrier
python crosscheck.py
```

`*.trec` 是标准 TREC 格式。分数列只表示名次，因为融合分数会并列。没有返回结果的问题记 0 分，用 `trec_eval` 时请加 `-c`。

## 新融合

普通问题的得分是：

```
0.3 / (60 + BM25 名次) + 1.7 / (60 + 向量名次 + 300 × 余弦差)
```

余弦差是向量第一名与当前文本的相似度之差。原有融合是 `1 / (60 + BM25 名次) + 1 / (60 + 向量名次)`。

问题里有大写缩写、型号、带分隔符的信号名、十六进制或井号编号时，恢复等权融合，以保住精确匹配。代码在 [fusion.py](fusion/fusion.py)，只用标准库。已知弱点在 [NOTES.md](fusion/NOTES.md)，例如小写型号和紧贴汉字的纯数字可能漏判。

## 怎样避免对着考题调参

- **规则先写。** [第一份方案](PROTOCOL.md)写于计算任何排序之前，[融合方案](FUSION_PROTOCOL.md)写于得到 T2Retrieval 的任何分数之前。
- **数据分开。** 参数只在 T2Retrieval 随机一半的 11,406 道题上选。另一半在冻结之后才使用，只运行一次。
- **候选全部公布。** 30 个方案的分数都在 [candidates.json](fusion/candidates.json)。选中的方案在调参的一半上得 83.21。
- **实现和检验分开。** 融合由 `gpt-6.3-astra` 通过 Codex CLI 实现，任务说明见 [TASK.md](fusion/TASK.md)。候选表、检验程序和最终检验由 Claude 完成，并检查了实现者执行过的全部命令，没有发现它读取检验数据。

有两点削弱了这份证据。DuRetrieval 是第二次使用，问题就是在它上面发现的，所以它只能说明问题是否修好。方案写定后没有先推送到公开位置，所以没有第三方时间证明。

## 第一次检验：原有的检索

DuRetrieval 全部 2,000 个问题和 100,001 段文本：

| 配置 | nDCG@10 | 95% 区间 | Recall@10 | MRR@10 | 前五条命中 | 没有返回结果 |
|---|---:|---:|---:|---:|---:|---:|
| `dense` 只用向量 | 84.04 | 83.06–85.02 | 86.35 | 90.75 | 96.05 | 0 |
| `hybrid` 等权融合，主配置 | 75.27 | 74.08–76.49 | 76.61 | 86.28 | 92.90 | 0 |
| `pipeline` 项目原样流水线 | 70.61 | 69.21–72.01 | 71.58 | 81.28 | 87.35 | 112 |
| `bm25` 只用关键词 | 60.44 | 59.02–61.85 | 61.49 | 74.90 | 85.60 | 0 |

等权融合让较弱的 BM25 和较强的向量有同样的发言权：

| 问题分组 | 题数 | `dense` | `bm25` | `hybrid` |
|---|---:|---:|---:|---:|
| 向量更好 | 1,502 | 86.8 | 53.6 | 73.2 |
| 两者相同 | 300 | 77.1 | 77.1 | 77.9 |
| BM25 更好 | 198 | 73.9 | 86.9 | 87.1 |

`pipeline` 又低 4.66 分，其中 4.14 分来自 112 个没有返回结果的问题。109 个被误认为指定了库里没有的数控系统，3 个被当成报警号。这些规则只适合数控资料。

## 不能在这里复核的部分

- **数控题没有退步。** 这是第三条标准。项目有 613 道数控开发题，新融合没有改变前五条找齐（305/305）、筛选后找齐（305/305）和负例拒答（308/308）。但正确记录排在第一的题从 294 道降到 284 道，另有 1 题多保留了一条非目标证据。这些题依据受版权保护的手册编写，手册、索引和题目都没有公开。融合方案里称它们“公开”，是指在项目内部早已用过，不是可以下载。
- **从头生成排序。** 需要项目的 `industrial_rag` 源码，目前没有公开。`bench.py` 的 `embed`、`index`、`rank`，`bench_fusion.py` 的 `run`，以及 `candidates.py` 和 `cnc_check.py` 都依赖它。

两个数据集都是通用网页搜索。这些成绩不代表维修诊断准确率，也没有测拒答和回答生成。新融合还没有合并到项目主代码。

## 其他说明

- 第一次检验开始算向量之后、计算任何分数之前，修过一次 `bench.py`：多个进程原本会共用一条网络连接，可能拿错向量。
- 向量只取每段前 2,000 个字符，BM25 用全文。DuRetrieval 有 897 段被截短。`results/run.json` 的 `over_limit` 是 898，因为其中一段恰好 2,000 字。
- 公开前删去了 `TASK.md` 里的本机路径，以及 `results/pipeline-notes.json` 里的问题原文片段，只保留原因分类。其余结果文件与运行时一致，指纹在各个 `run.json` 和 [frozen.txt](results/fusion/frozen.txt) 里。

## 数据与许可

代码和文档采用 [MIT 许可证](LICENSE)。这里不附带数据集原文和标注，只有编号和名次。

- [mteb/DuRetrieval](https://huggingface.co/datasets/mteb/DuRetrieval)，版本 `8d9b3d6a6a62b7fd2d4df0821d612366dc52d14e`，页面没有写明许可证。
- [mteb/T2Retrieval](https://huggingface.co/datasets/mteb/T2Retrieval)，版本 `921dd3af6e78d1ae7ee0368aa8d7eaee02c8f08e`，Apache-2.0。
