# Hybrid RAG 检索消融评测报告（spec/62 §9，程序自动生成）

- 数据集：tests\evaluators\rag_dataset.json（version=1.0，type=eval，71 条样本）
- 截断 K=10；Embedding 后端：onnx（fake_embedding=False）
- Embedding 说明：
- 通道与模块接线：{"bm25": "available", "exact": "available", "rank_fusion": "src.knowledge.rank_fusion", "schema_graph": "src.knowledge.schema_graph", "context_assembler": "src.knowledge.context_assembler", "few_shot_retriever": "src.knowledge.few_shot_retriever", "reranker": "src.knowledge.reranker:LightweightCandidateReranker", "prompt_table_selection": "src.graph.nodes.generate_sql:select_prompt_tables", "prompt_protections": "src.graph.nodes.generate_sql:_join_path_protections"}
- shuffle_seed=7，实验组执行顺序：hybrid_rrf_graph_rerank → full → hybrid_rrf_graph → baseline → hybrid_rrf → dense_only → bm25_only
- 顺序稳定性检查（程序自动对比：当前运行 vs 参考报告逐模式核心指标（排除 latency_ms 墙钟字段））：两种执行顺序下核心指标逐字段一致：检索指标与实验组执行顺序无关（组间零缓存污染）；参考报告=docs\eval\hybrid_rag_real_embedding_report.json（seed=42），stable=True，差异=无

## 统计口径

- 嵌入计数四口径分离：doc_encode_calls（文档预编码，语料准备，跨实验组共享）/ query_encode_calls（查询编码）/ request_reuse_hits（请求内复用）/ cross_request_cache_hits（跨请求缓存命中，评测中恒 0：每案例独立请求作用域，业务中存在持久缓存时大于 0）。
- 每个实验组独立 EmbeddingStats 与查询向量缓存；冷启动（每组第一个案例 cold_start_latency_ms）与预热（warm P50/P95）分开统计。
- 越权分类：表/知识/模板按 authorized_ids 等值判定；列按其所属表授权推导（数据集 authorized_ids 不含列 ID）；桥接表为图谱补全引入的新表单独计数。
- 空相关集合的指标分母只计有标注样本（有效样本数见「每指标有效样本数」表）。
- 与真实业务编排的固定差异：图谱种子只用融合表候选（真实业务叠加 _TABLE_LEXICAL_HINTS 词面种子，评测层不引入业务词典）；数据源方言由语料模板多数派推导；重排 top_n 取候选总数（真实默认 20）；RRF top_k 取融合候选总数（真实默认 50）；未启用 apply_type_quota 类型配额。

## 一、消融对照（阶段一：检索候选）

| 模式 | Table R@1 | Table R@3 | Table R@5 | Table R@10 | 完整召回@5 | 完整召回@10 | Column R@5 | Column R@10 | Knowledge R@10 | NDCG@10 | MRR@10 | Few-shot Hit | 越权率 | 桥接表命中 | 通道调用 d/b/e,rrf,graph,rerank,few_shot | miss/rank/join | 状态 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid_rrf_graph_rerank | 0.4418 | 0.7804 | 0.8730 | 0.8889 | 0.8413 | 0.8730 | 0.6270 | 0.7407 | 0.9405 | 0.7478 | 0.7087 | 1.0000 | 0.0000 | 1.0000 | 213/71/71,71,71,71,0 | 6/2/0 | ok |
| full | 0.4418 | 0.7804 | 0.8730 | 0.8889 | 0.8413 | 0.8730 | 0.6270 | 0.7407 | 0.9405 | 0.7478 | 0.7087 | 1.0000 | 0.0000 | 1.0000 | 213/71/71,71,71,71,71 | 6/2/0 | ok |
| hybrid_rrf_graph | 0.4418 | 0.7725 | 0.8730 | 0.8889 | 0.8413 | 0.8730 | 0.6270 | 0.7407 | 0.9405 | 0.7486 | 0.7114 | 1.0000 | 0.0000 | 1.0000 | 213/71/71,71,71,0,0 | 6/2/0 | ok |
| baseline | 0.1032 | 0.1032 | 0.1032 | 0.1032 | 0.0794 | 0.0794 | 0.1164 | 0.1164 | 0.5689 | 0.1086 | 0.1270 | 1.0000 | 0.0000 | 0.0000 | 0/0/0,0,0,0,0 | 55/3/10 | ok |
| hybrid_rrf | 0.4418 | 0.7487 | 0.8016 | 0.8016 | 0.7619 | 0.7619 | 0.6270 | 0.7407 | 0.9405 | 0.7077 | 0.6958 | 1.0000 | 0.0000 | 0.0000 | 213/71/71,71,0,0,0 | 10/5/10 | ok |
| dense_only | 0.1429 | 0.2698 | 0.2778 | 0.2778 | 0.2063 | 0.2063 | 0.2778 | 0.3968 | 0.6365 | 0.2390 | 0.2593 | 1.0000 | 0.0000 | 0.0000 | 213/0/0,0,0,0,0 | 41/9/10 | ok |
| bm25_only | 0.5212 | 0.7566 | 0.7937 | 0.7937 | 0.7460 | 0.7460 | 0.6587 | 0.7302 | 0.9270 | 0.7488 | 0.7672 | 1.0000 | 0.0000 | 0.0000 | 0/71/0,0,0,0,0 | 10/6/10 | ok |

每指标有效样本数（n）见「六、每指标有效样本数」与 JSON extended_metrics.metric_sample_sizes；Knowledge R@10 / MRR@10 / NDCG@10 的 K 与主截断 --k 一致。

## 二、Embedding 统计（按实验组独立）

| 模式 | query_encode_calls | request_reuse_hits | reuse_rate | cross_request_cache_hits | encode_time_ms | 冷启 P50/P95(warm) ms |
|---|---|---|---|---|---|---|
| hybrid_rrf_graph_rerank | 71 | 142 | 0.6667 | 0 | 386.74 | 18.43 / 16.95 / 27.86 |
| full | 71 | 142 | 0.6667 | 0 | 440.89 | 189.82 / 26.64 / 41.41 |
| hybrid_rrf_graph | 71 | 142 | 0.6667 | 0 | 537.72 | 12.35 / 16.19 / 31.85 |
| baseline | 71 | 142 | 0.6667 | 0 | 366.32 | 67.08 / 56.00 / 72.76 |
| hybrid_rrf | 71 | 142 | 0.6667 | 0 | 477.22 | 11.72 / 15.34 / 30.28 |
| dense_only | 71 | 142 | 0.6667 | 0 | 367.16 | 11.36 / 9.91 / 15.66 |
| bm25_only | 0 | 0 | N/A | 0 | 0.00 | 2.57 / 4.07 / 6.23 |

全量文档预编码（doc_encode_calls，语料准备、跨组共享）：185

## 三、阶段二：最终 Prompt 注入（真实 select_prompt_tables + select_context 链路）

| 模式 | final_table_recall(n=) | final_column_recall(n=) | 桥接保留(n=) | JOIN 字段保留(n=) | 指标保留(n=) | FS 命中(n=) | 无关比例 | prompt_chars(估) | 融合→注入/裁剪 | few_shot_calls |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid_rrf_graph_rerank | 0.8889 (n=63) | 0.8783 (n=63) | 1.0000 (n=10) | 1.0000 (n=65) | 0.9923 (n=26) | 0.0000 (n=12) | 0.6946 | 5073 | 2569→2291 (grounding 裁剪 0，表裁剪 0) | 0 |
| full | 0.8889 (n=63) | 0.8783 (n=63) | 1.0000 (n=10) | 1.0000 (n=65) | 0.9923 (n=26) | 0.7500 (n=12) | 0.7119 | 5073 | 2569→2478 (grounding 裁剪 0，表裁剪 0) | 71 |
| hybrid_rrf_graph | 0.8889 (n=63) | 0.8783 (n=63) | 1.0000 (n=10) | 1.0000 (n=65) | 0.9923 (n=26) | 0.0000 (n=12) | 0.6946 | 5073 | 2569→2291 (grounding 裁剪 0，表裁剪 0) | 0 |
| baseline | - | - | - | - | - | - | - | - | - | - |
| hybrid_rrf | 0.8016 (n=63) | 0.7989 (n=63) | 0.7500 (n=10) | 0.0000 (n=0) | 0.9923 (n=26) | 0.0000 (n=12) | 0.7356 | 4425 | 2472→2194 (grounding 裁剪 0，表裁剪 0) | 0 |
| dense_only | 0.2778 (n=63) | 0.2884 (n=63) | 0.0500 (n=10) | 0.0000 (n=0) | 0.5404 (n=26) | 0.0000 (n=12) | 0.8491 | 3017 | 1915→1637 (grounding 裁剪 0，表裁剪 0) | 0 |
| bm25_only | 0.7937 (n=63) | 0.7910 (n=63) | 0.7000 (n=10) | 0.0000 (n=0) | 0.9538 (n=26) | 0.0000 (n=12) | 0.5262 | 2503 | 1129→1062 (grounding 裁剪 0，表裁剪 0) | 0 |

## 四、分组指标（table_recall@5 / ndcg@10）

| 模式 | 全量(n=) | 困难 hard(n=) | 跨表 join(n=) |
|---|---|---|---|
| hybrid_rrf_graph_rerank | R@5=0.8730 NDCG=0.7478 (n=71) | R@5=0.8750 NDCG=0.6466 (n=15) | R@5=0.9500 NDCG=0.7706 (n=10) |
| full | R@5=0.8730 NDCG=0.7478 (n=71) | R@5=0.8750 NDCG=0.6466 (n=15) | R@5=0.9500 NDCG=0.7706 (n=10) |
| hybrid_rrf_graph | R@5=0.8730 NDCG=0.7486 (n=71) | R@5=0.8750 NDCG=0.6425 (n=15) | R@5=0.9500 NDCG=0.7673 (n=10) |
| baseline | R@5=0.1032 NDCG=0.1086 (n=71) | R@5=0.0000 NDCG=0.0000 (n=15) | R@5=0.0500 NDCG=0.0613 (n=10) |
| hybrid_rrf | R@5=0.8016 NDCG=0.7077 (n=71) | R@5=0.8750 NDCG=0.6183 (n=15) | R@5=0.9500 NDCG=0.7480 (n=10) |
| dense_only | R@5=0.2778 NDCG=0.2390 (n=71) | R@5=0.0625 NDCG=0.0383 (n=15) | R@5=0.2000 NDCG=0.1839 (n=10) |
| bm25_only | R@5=0.7937 NDCG=0.7488 (n=71) | R@5=0.8750 NDCG=0.7899 (n=15) | R@5=0.9500 NDCG=0.8545 (n=10) |

## 四点五、baseline 等价性回归护栏（baseline runner vs 真实 search_knowledge）

- 方法：BaselineModeRunner 直接调用真实 src.knowledge.retrieval.search_knowledge baseline 分支（零复刻）；本段为接线回归护栏，对拍 = runner 独立重跑 vs 真实 search_knowledge 直调，原始顺序逐 ID 比较（禁止重排）
- 对拍深度=20，案例数=71（全量，禁止抽样）
- Top-1 一致率=1.0000，Top-5 排序一致率=1.0000，Top-10 排序一致率=1.0000，Top-20 集合一致率=1.0000，第一张候选表一致率=1.0000
- 评测边界：本 baseline 等价性证明范围 = 知识检索阶段；Schema 筛选阶段的 baseline 行为（SchemaManager ≤30 表全量 / 语义搜索+词面+一跳 FK）未纳入本对拍（大规模变体使用真实 SchemaManager 筛选，见 large_corpus_metrics）。禁止声称完整生产系统等价

## 五、大规模变体（扩展语料参与检索 + 真实 SchemaManager >30 表筛选）

- 扰动语料：干扰表 每数据源 40 张 × 30 列（中性命名 extra_table_ds*/extra_col_*、描述与注释为空，与评测查询零词面关联），进入 DatasetCorpus 语料（表级 IndexedDocument）真实参与 BM25/Dense/Exact/RRF 检索竞争，并进入 Schema 快照参与真实 SchemaManager >30 表筛选竞争；示例 ID：["extra_table_ds0_00", "extra_table_ds0_01", "extra_table_ds0_02", "extra_table_ds0_03", "extra_table_ds0_04"]
- 表规模流转：初始（快照均值）=51.35 → 检索召回均值=5.76 → SchemaManager 筛选后均值=20.39 → 最终注入均值=20.39
- 真实 Schema 筛选：模式=full，触发 >30 表判定案例=71/71，hybrid 调用=71（异常=0，空命中回退全量=0），Schema JOIN 路径总数=3492
- 误删与归因：mis_dropped_tables=0（required=0，桥接=0），JOIN 字段误删=0；归因 {"recall_miss": 8, "schema_filter_drop": 0, "trimming_drop": 0, "none": 101}
- 归因口径：逐必要表（relevant ∪ required）归因：recall_miss=检索候选未出现；schema_filter_drop=被真实 SchemaManager 筛选丢弃；trimming_drop=被 select_prompt_tables 预算裁剪丢弃；none=存活到最终注入。mis_dropped_* = 后两类合计（检索已召回却被下游误删）
- 触发预算裁剪案例：71/71（平均注入 20.394366 张表，裁剪 30.957746 张）
- final_table_recall=1.0000，final_column_recall=1.0000，桥接保留=1.0000，JOIN 字段保留见 JSON
- 指标保留=0.9923，FS 命中=0.7500，无关比例=0.8010，prompt_chars 均值=17653
- 边界声明：边界声明：本大规模变体已把干扰表纳入检索语料与 Schema 快照，并调用真实 SchemaManager._filter_relevant_tables（>30 表判定 + hybrid 多通道筛选）。但完整生产编排仍存在未模拟环节：生产 retrieve_schema_node 的缓存/内省来源、知识检索候选与 Schema 筛选之间的候选交互与生产不完全一致。本评测证明 = Schema 筛选阶段 + 上下文裁剪阶段在真实实现下的效果，不声称完整生产系统等价
- 独立 Embedding 统计：query_encode=71，misc_doc_encode=80，schema_doc_encode=23（schema 文档 204 条）

## 六、每指标有效样本数（逐模式 n 值；JSON 见 extended_metrics.metric_sample_sizes）

- hybrid_rrf_graph_rerank：table_recall@1=n=63，table_recall@3=n=63，table_recall@5=n=63，table_recall@10=n=63，table_complete_recall@5=n=63，table_complete_recall@10=n=63，column_recall@5=n=63，column_recall@10=n=63，knowledge_recall@10=n=37，few_shot_hit_rate=n=12，join_coverage=n=10，mrr@10=n=63，ndcg@10=n=63，join_path_valid_rate=n=442
- full：table_recall@1=n=63，table_recall@3=n=63，table_recall@5=n=63，table_recall@10=n=63，table_complete_recall@5=n=63，table_complete_recall@10=n=63，column_recall@5=n=63，column_recall@10=n=63，knowledge_recall@10=n=37，few_shot_hit_rate=n=12，join_coverage=n=10，mrr@10=n=63，ndcg@10=n=63，join_path_valid_rate=n=442
- hybrid_rrf_graph：table_recall@1=n=63，table_recall@3=n=63，table_recall@5=n=63，table_recall@10=n=63，table_complete_recall@5=n=63，table_complete_recall@10=n=63，column_recall@5=n=63，column_recall@10=n=63，knowledge_recall@10=n=37，few_shot_hit_rate=n=12，join_coverage=n=10，mrr@10=n=63，ndcg@10=n=63，join_path_valid_rate=n=442
- baseline：table_recall@1=n=63，table_recall@3=n=63，table_recall@5=n=63，table_recall@10=n=63，table_complete_recall@5=n=63，table_complete_recall@10=n=63，column_recall@5=n=63，column_recall@10=n=63，knowledge_recall@10=n=37，few_shot_hit_rate=n=12，join_coverage=n=10，mrr@10=n=63，ndcg@10=n=63，join_path_valid_rate=n=0
- hybrid_rrf：table_recall@1=n=63，table_recall@3=n=63，table_recall@5=n=63，table_recall@10=n=63，table_complete_recall@5=n=63，table_complete_recall@10=n=63，column_recall@5=n=63，column_recall@10=n=63，knowledge_recall@10=n=37，few_shot_hit_rate=n=12，join_coverage=n=10，mrr@10=n=63，ndcg@10=n=63，join_path_valid_rate=n=0
- dense_only：table_recall@1=n=63，table_recall@3=n=63，table_recall@5=n=63，table_recall@10=n=63，table_complete_recall@5=n=63，table_complete_recall@10=n=63，column_recall@5=n=63，column_recall@10=n=63，knowledge_recall@10=n=37，few_shot_hit_rate=n=12，join_coverage=n=10，mrr@10=n=63，ndcg@10=n=63，join_path_valid_rate=n=0
- bm25_only：table_recall@1=n=63，table_recall@3=n=63，table_recall@5=n=63，table_recall@10=n=63，table_complete_recall@5=n=63，table_complete_recall@10=n=63，column_recall@5=n=63，column_recall@10=n=63，knowledge_recall@10=n=37，few_shot_hit_rate=n=12，join_coverage=n=10，mrr@10=n=63，ndcg@10=n=63，join_path_valid_rate=n=0

## 七、诚实披露与局限

1. 全部使用确定性 Fake Embedding（fake_embedding=true）时，Dense 通道语义质量不代表真实嵌入下的表现；真实嵌入路径已预留（--real-embedding）。
2. 图谱补全种子只用融合表候选；真实业务还会叠加 _TABLE_LEXICAL_HINTS 词面种子，本运行器不引入业务词典，多跳召回可能低于真实链路（大规模变体的 Schema 筛选阶段调用真实 SchemaManager，词面通道按生产行为生效）。
3. 数据源方言由语料 SQL 模板多数派推导（并列取字典序最小），Few-shot 方言过滤受此近似影响，非相关方言模板不会注入。
4. 重排 top_n 取候选总数、RRF top_k 不截断、未启用 apply_type_quota：阶段一指标基于完整候选集合，与真实业务默认配置存在编排差异（见统计口径）。
5. prompt_chars 为 len() 估算值（Schema 渲染 + grounding 候选成本 + 枚举 JSON），不含指令模板与提示词框架。
6. 大规模变体干扰表由语料派生（中性命名 extra_table_*，描述与注释为空），已纳入检索语料与 Schema 快照并真实参与各通道与 SchemaManager 筛选竞争；其命名/列名未针对评测查询做任何特殊设计。
7. baseline 等价性证明范围 = 知识检索阶段（runner 零复刻直调真实 search_knowledge）；Schema 筛选阶段的 baseline 行为未纳入对拍；完整生产编排（Schema 缓存/内省来源等）未模拟，不声称完整生产系统等价。
8. 阶段一（检索候选）与阶段二（Prompt 注入）独立统计，样本口径不同，指标不可直接比较（见 stage_scope_note）。
7. stale_leak_count 合计=418：过期知识仍被召回——语料为静态快照，未模拟删除/更新事件的索引失效，属遗留改进项。
9. 越权分类合计（全模式）：{"table": 0, "column": 0, "knowledge": 0, "template": 0, "bridge_table": 0}——全部为 0，红线达标。

## 八、重复运行方式

```bash
# 正式评测（7 模式全量 + 组顺序随机化 + 大规模变体）
python -m tests.evaluators.hybrid_rag_eval --dataset tests/evaluators/rag_dataset.json \
    --modes baseline,dense_only,bm25_only,hybrid_rrf,hybrid_rrf_graph,hybrid_rrf_graph_rerank,full \
    --k 10 --output docs/eval/hybrid_rag_report.json --shuffle-seed 42 --large-corpus

# 调参集（验证权重/参数用，禁止用于报告最终数值）
python -m tests.evaluators.hybrid_rag_eval --dataset tests/evaluators/rag_dataset_tuning.json \
    --modes hybrid_rrf_graph,hybrid_rrf_graph_rerank,full --k 10 --output docs/eval/hybrid_rag_tuning_report.json
```
