# 任务：连续分数感知的混合检索融合（fusion_v2）

第一版融合（`../fusion/fusion.py`，默认 `code_w0.15_g300`）已冻结归档，**严禁修改 `../fusion/` 下的任何文件**。本目录 `fusion_v2/` 在不动索引、不改主库的前提下，单独解决第一版融合暴露出的两个机理缺陷：

1. **BM25 侧只看名次、不看分数，且依赖正则硬切换**：
   - 第一版在向量侧引入了余弦差惩罚 `300 * (best_cosine - cosine)`，但 BM25 侧仍是纯名次 `0.3 / (60 + bm25_rank)`，无法区分“高 IDF 专名/罕见术语的强匹配（BM25 分数高、领先幅度大）”与“高频虚词擦边的弱匹配（BM25 分数低）”。
   - 第一版依赖正则 `has_identifier(query, "code")` 遇大写缩写或代码时**硬切换**回无余弦差保护的等权 RRF（`bm25=0.5, gap=0`）：既会在含普通大写缩写/编号的通用语义问句上产生断崖退化，又会漏判小写型号以及**纯中文高 IDF 专业术语**。
2. **613 道数控开发题出现两项未设防退步**：
   - 见 `../fusion/cnc.json`：第一版虽然保住了 `top5=305`、`kept=305`、`refused=308`，但正例 `mrr` 从 `0.982` 跌至 `0.962`（13 道纯中文专业术语题丢了第一名），且 `extra_kept` 从 `0` 增至 `1`。

## 目标

设计、实现并验证一种**利用两路原始分数（`cosine` 与 `bm25_score`）的连续融合函数**（无正则退回等权 RRF 的断崖；若比较含标识符特征的对照项，也不得退回 `gap=0` 的纯名次等权），在 T2Retrieval 可见半集（11,406 题）上显著超越纯向量（`81.75257`）与第一版 `code_w0.15_g300`（`83.20903`），同时在 613 道数控开发题上消除或显著修复 `mrr` 与 `extra_kept` 退步。

## 选择规则

1. **数控五项零退步门槛**（对 613 道数控开发题离线回放，对照现有等权融合 `before`：`top5=305, kept=305, refused=308, extra_kept=0, mrr=0.982`）：
   - 硬门槛：`top5 >= 305`、`kept >= 305`、`refused >= 308`、`extra_kept == 0`、且 `mrr >= 0.982`（若全部候选均无法同时满足 `mrr >= 0.982` 与 `refused == 308`，须在 `NOTES.md` 如实说明权衡边界，并退选满足前四项且 `mrr >= 0.975` 的方案，不得为个别题目硬编码特例）。
2. **可见集排序**：通过门槛的候选按 `../data/fusion/t2.npz`（11,406 题）百分制平均 `nDCG@10` 从高到低排序。
3. **并列规则**：与最高分相差严格小于 `0.1` 分的候选视为并列，依次优先：① 需要调的参数个数 `n_params` 更少；② 无查询正则分支（纯连续分数函数优先）；③ 原始 `nDCG@10` 更高。
4. **完整存档**：试过的全部候选（必须包含三个对照基准：`equal` 原等权 RRF、`dense` 纯向量、`v1_code_w0.15_g300` 第一版冻结方案）及其参数、T2 可见集 `nDCG@10`、数控五项指标（`top5, kept, refused, extra_kept, mrr`）全部写入 `candidates.json`。

## 只能写当前目录（`public-bench/fusion_v2/`），交付文件

1. `fusion.py`，包含 `fuse(lexical, dense, query)`：
   - 输入输出契约与 `../fusion/fusion.py` 及 `../bench_fusion.py`、`../cnc_check.py` 完全兼容：
     - `lexical` 和 `dense` 都是按名次排好的字典 `{parent_id: (row, 原始分数)}`，首项名次为 1；任一路可能为空，`lexical` 在精确报警模式下可能含 `0` 分记录。
     - 返回 `{parent_id: (row, score)}`，覆盖两路并集，调用方按 `(-score, row)` 取前 K 条。
     - `row` 取对该条记录**贡献较大**一路的子块行号，贡献相同时取较小行号；注意验证 `row` 选择对数控门控（`kept / refused / extra_kept`）的影响。
     - 注意 `src/industrial_rag/retrieval/hybrid.py` 第 455 行对多关键词全交集命中会在融合分上另加 `1 / 61`（约 `0.016393`），请合理设计融合输出分数的尺度（例如缩放使单条高置信记录分数量级与 `1 / 61` 相容，并在 `cnc_check.py` 真实流水线回放中实测验证）。
   - 只用 Python 标准库，结果确定，不读文件，不联网。两路各 10 万条时单次调用耗时不超过现有 `_fuse` 的 1.5 倍。
   - **最多 2 个可调参数**，不得针对具体题目、厂商名或数据集写特例。
2. `tune.py`：在 T2 可见半集上向量化评估全部候选并核对数控五项指标，生成 `candidates.json`，将按规则选出的方案冻结为 `fusion.py` 的 `DEFAULT`。
3. `cnc.json`：对冻结后的 `fusion.py` 运行 `../cnc_check.py check` 生成的正式输出。
4. `test_fusion.py`（`unittest`）：覆盖空输入、单路输入、`0` 分记录、并列与 `row` 选择、确定性、`tune.py` 向量化计算与 `fuse` 逐条计算在合成样本及 T2 可见半集抽样题上的 Top-10 一致性、耗时基准以及归档完整性。
5. `NOTES.md`（一页以内，中文）：说明公式机理、参数量纲与 `1/61` 加票相容性、候选对比结果、已知局限及移植到 `HybridRetriever._fuse` 的改动点。

## 可用的数据与命令

- 可见调参集：`../data/fusion/t2.npz` 与 `../data/fusion/t2-queries.json`（字段定义同 `../fusion/TASK.md`）。
- 只读参考：`../fusion/`（第一版实现与分数）、`../../src/industrial_rag/retrieval/hybrid.py`、`../cnc_check.py`、`../FUSION_PROTOCOL.md`。
- 数控退步检查（纯 CPU 离线回放，不需要模型服务）：
  ```bash
  PYTHONHASHSEED=0 <项目根目录>/.venv/bin/python -B ../cnc_check.py check fusion.py cnc.json
  ```

## 严禁触碰（事后逐条审计执行日志）

- **严禁读取** `public-bench/data/` 下除 `fusion/` 以外的任何目录或文件（严禁读 `fusion-held/`、`duretrieval*`、`t2retrieval*`、`work*`、`private-originals/`、`codex-log/`）。
- **严禁读取** `public-bench/results/`、`public-bench/README.md`。
- **严禁读取** `eval/p1/holdout.jsonl`、`eval/round7_forward.jsonl`、`data/r7/`、`docs/evidence/`。
- **严禁修改** 当前目录 `public-bench/fusion_v2/` 以外的任何文件（包括 `../fusion/` 和项目 `src/`），不提交 Git，不联网，不启动或调用 Ollama，不使用 GPU。
