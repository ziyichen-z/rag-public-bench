# 工业维修 RAG：检索模块的公开评测

这里是一个工业维修问答项目的混合检索（BM25 + BGE-M3 向量）在两个公开中文数据集上的成绩。逐题排序全部公开，任何人都能用官方标注重新计分，不需要显卡。

**English summary.** Public benchmark of the hybrid retriever (BM25 + BGE-M3) from an industrial-maintenance RAG project. The original equal-weight fusion scored below dense-only retrieval. After three revisions, tuned only on one half of T2Retrieval, nDCG@10 on the 11,406 held-out questions rose from 77.58 to 84.58, against 81.22 for dense-only. On DuRetrieval it rose from 75.27 to 84.42, not below dense-only at 84.04 (95% CI of the difference: −0.04 to +0.79). Every ranking is included and can be rescored against the official labels.

## 结果

指标是 nDCG@10（百分制），衡量正确段落在前十条里排得多靠前。

| 方案 | T2Retrieval，没参与调参的一半 | DuRetrieval |
|---|---:|---:|
| 题数 | 11,406 | 2,000 |
| 原有的等权融合 | 77.58 | 75.27 |
| 只用向量 | 81.22 | 84.04 |
| 第一版 | 82.90 | 83.97 |
| 第二版 | 84.05 | 84.10 |
| **第三版，当前版本** | **84.58** | **84.42** |

第三版与其他方案的差值，括号内是 95% 区间：

| 对照 | T2Retrieval | DuRetrieval |
|---|---:|---:|
| 原有的等权融合 | +7.00（6.72 到 7.29） | +9.15（8.43 到 9.85） |
| 只用向量 | +3.37（3.12 到 3.62） | +0.38（−0.04 到 0.79） |
| 第二版 | +0.53（0.43 到 0.63） | +0.32（0.12 到 0.52） |

- **原有的等权融合比只用向量更差。** 两个数据集都是如此，这是要修的问题。
- **第三版在 DuRetrieval 上只能说不低于纯向量。** 差值区间刚好跨过 0，还不能说明显更好。
- **评测程序经过校准。** BGE-M3 纯向量在 DuRetrieval 上的公开成绩是 84.03（[HyReC 论文表 1](https://arxiv.org/pdf/2506.21913)），这里跑出 84.04。同一张表里，BGE-M3 自带的混合模式是 84.52。

## 自己复核

需要 Python 3.12 或以上。只下载约 1.5 MB 的官方标注，就能从公开的逐题排序重新计算全部分数和区间：

```bash
git clone https://github.com/ziyichen-z/rag-public-bench
cd rag-public-bench
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python prepare.py labels data

# 第二版和第三版
python compare.py score data/t2retrieval/qrels.tsv results/fusion_v3/t2-held results/fusion/t2-held --check
python compare.py score data/duretrieval/qrels.tsv results/fusion_v3/duretrieval results/fusion/duretrieval --check

# 原有检索和第一版
python bench.py score data/duretrieval/qrels.tsv results --check
python bench_fusion.py score data/duretrieval/qrels.tsv results/fusion/duretrieval --check
python bench_fusion.py score data/t2retrieval/qrels.tsv results/fusion/t2-held --check
```

后五条命令都应输出“重新计分一致”。不想用这里的计分代码，可以改用通用工具：

```bash
pip install pytrec-eval-terrier
python crosscheck.py
```

`*.trec` 和 `*.trec.gz` 是标准 TREC 格式。分数列只表示名次，因为融合分数会并列。没有返回结果的问题记 0 分，用 `trec_eval` 时请加 `-c`。

## 当前的融合

```
1 + 余弦 + (1 − 最高余弦) × (0.008 × BM25 分数 + 0.25 × 字词覆盖)
```

- **向量越有把握，关键词的影响越小。** 最高余弦接近 1 时，后半部分几乎不起作用。
- **字词覆盖**是问题里的关键字词有多少真的出现在原文里，只对融合后的前 50 条计算。先去掉“怎么”“多少”这类疑问词，中文拆成相邻两字，英文、数字和型号保持完整。在这 50 条里越少见的字词，权重越大。

不需要显卡，也不需要重建索引。代码在 [fusion_v3/fusion.py](fusion_v3/fusion.py)，只用标准库。它只认字面，不认同义说法，其他局限见 [NOTES.md](fusion_v3/NOTES.md)。

## 三个版本

| 版本 | 做法 | 实现 | 按事先写定的标准 |
|---|---|---|---|
| [第一版](fusion/NOTES.md) | 降低 BM25 名次的权重，遇到编号时恢复等权 | `gpt-6.3-astra`，通过 Codex CLI | 三条过两条，DuRetrieval 比纯向量低 0.07 分 |
| [第二版](fusion_v2/NOTES.md) | 改用两路的原始分数，去掉对编号的特殊处理 | Codex CLI | 开发题五项门槛全部通过，与第三版一起检验 |
| [第三版](fusion_v3/NOTES.md) | 再核对问题字词是否出现在原文里 | Claude | 三条全部通过 |

## 怎样避免对着考题调参

- **规则先写。** 每一版的选择规则都写在比较候选之前：[原有检索](PROTOCOL.md)、[第一版](FUSION_PROTOCOL.md)、[第二版](fusion_v2/TASK.md)、[第三版](fusion_v3/PROTOCOL.md)。
- **数据分开。** 参数只在 T2Retrieval 随机一半的 11,406 道题上选。另一半和 DuRetrieval 只在冻结之后使用。
- **候选全部公布。** 三版试过的全部候选和分数分别在 [第一版](fusion/candidates.json)、[第二版](fusion_v2/candidates.json) 和 [第三版](fusion_v3/candidates.json) 的存档里。

下面几点削弱了这份证据：

- T2Retrieval 保留的一半用过两次：第一版一次，第二版和第三版合起来一次。DuRetrieval 用过三次，最初的问题也是在它上面发现的。
- 第三版的实现和检验都由 Claude 完成，没有独立的检验方。第一版和第二版由 Codex 实现、Claude 检验，操作记录里没有发现读取检验数据。
- 规则写定后没有先推送到公开位置，所以没有第三方时间证明。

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

- **数控题没有退步。** 项目有 613 道数控开发题。第三版的前五条找齐（305/305）、筛选后找齐（305/305）、负例拒答（308/308）和额外保留（0）都与等权融合相同，正确记录的平均倒数名次从 0.982 升到 0.987。这些题依据受版权保护的手册编写，手册、索引和题目都没有公开。规则文件里称它们“公开”，是指在项目内部早已用过，不是可以下载。它们反复用于开发，只能说明没有退步。
- **从头生成排序。** 需要项目的 `industrial_rag` 源码，目前没有公开。各脚本里生成向量、索引和排序的部分，以及 `candidates.py`、`cnc_check.py` 和各版的 `tune.py` 都依赖它或依赖未公开的候选表。相关测试在缺少这些文件时会自动跳过。

两个数据集都是通用网页搜索。这些成绩不代表维修诊断准确率，也没有测拒答和回答生成。新融合还没有合并到项目主代码。

## 其他说明

- 第一次检验开始算向量之后、计算任何分数之前，修过一次 `bench.py`：多个进程原本会共用一条网络连接，可能拿错向量。
- 向量只取每段前 2,000 个字符，BM25 用全文。DuRetrieval 有 897 段被截短。`results/run.json` 的 `over_limit` 是 898，因为其中一段恰好 2,000 字。
- 公开前删去了两份 `TASK.md` 里的本机路径，以及 `results/pipeline-notes.json` 里的问题原文片段，只保留原因分类。其余结果文件与运行时一致，指纹在各个 `run.json`、[第一版 frozen.txt](results/fusion/frozen.txt) 和 [第三版 frozen.txt](results/fusion_v3/frozen.txt) 里。

## 数据与许可

代码和文档采用 [MIT 许可证](LICENSE)。这里不附带数据集原文和标注，只有编号和名次。

- [mteb/DuRetrieval](https://huggingface.co/datasets/mteb/DuRetrieval)，版本 `8d9b3d6a6a62b7fd2d4df0821d612366dc52d14e`，页面没有写明许可证。
- [mteb/T2Retrieval](https://huggingface.co/datasets/mteb/T2Retrieval)，版本 `921dd3af6e78d1ae7ee0368aa8d7eaee02c8f08e`，Apache-2.0。
