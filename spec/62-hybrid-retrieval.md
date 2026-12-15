# 62. 面向 Text-to-SQL 的结构化混合检索（Hybrid RAG）

状态：动态 ｜ 优先级：P1 ｜ 日期：2026-12-14 ｜ 依赖：spec/23 §3.3、spec/44、spec/51、spec/53、spec/55、spec/61

## 1. 目标与非目标

目标：在现有检索边界（6.8.2 search_knowledge、6.8.7 混合召回、6.8.9 LightweightReranker、6.8.10 RetrievalEvaluation、SchemaManager 语义筛选）之上，增量建设多通道结构化混合检索，提升 Text-to-SQL 上下文质量：

1. 中文业务术语 ↔ 英文字段召回（现仅 60 组硬编码词面字典，schema_manager.py `_TABLE_LEXICAL_HINTS`）。
2. 字段名/缩写/枚举值精确标识符召回。
3. 多表查询中间桥接表与 JOIN 字段补全（现仅一跳 FK 扩张）。
4. 多知识来源协同与 RRF 融合（现为线性加权 `_fused_score`）。
5. 动态 Few-shot 历史 SQL 有效回流（现 `few_shot_examples` 恒为空）。
6. Token 感知上下文组装与消融评测。

非目标：不引入 Elasticsearch/OpenSearch 等外部索引设施（spec/23 决策 4：轻量 BM25 预授权）；不改变 Evidence/Citation 契约（spec/51）；不改变 Prompt 注入防护与 SQL 工具权限（spec/61）；不接入 BIRD/Spider 端到端评测（预留接口）。

## 2. 检索流水线与模式

```
用户问题
  → 查询标准化（tokenizer：snake_case/camelCase 拆分 + 中文二元组）
  → 多通道并行召回（各通道逐授权过滤组下推，禁止先全局召回后过滤）
  │   ├─ Dense Retrieval（复用 VectorStore，请求级向量复用）
  │   ├─ BM25 Sparse Retrieval（进程内倒排索引，独立召回）
  │   └─ Exact Match（表名/字段/table.column/指标编码/枚举/缩写）
  → RRF 融合去重（stable resource_id）
  → Schema Graph 有界多跳补全（≤3 跳，真实外键优先，同名推断低置信）
  → Reranker（Lightweight 默认 / Cross-Encoder 可选，不可用自动降级）
  → 分类型上下文选择（P0/P1/P2 优先级 + 异构配额）
  → 动态 Prompt 预算组装（复用 prompt_budget）
```

逻辑模式（`retrieval.mode` 配置，可独立回退）：

| 模式 | 内容 |
|------|------|
| baseline | 完全走现有实现（6.8.7 线性融合 + LightweightReranker + 一跳 FK），行为不变 |
| hybrid_rrf | BM25 + Exact + Dense + RRF |
| hybrid_rrf_graph | + Schema Graph 多跳补全 |
| hybrid_rrf_graph_rerank | + 统一 Reranker |
| full | + 动态 Few-shot + 上下文组装优化 |

## 3. 数据契约（src/knowledge/retrieval_contracts.py）

- `RetrievalQuery`：查询 + 授权边界（filter_groups 复用 `build_accessible_knowledge_filters`，逐组下推）。
- `RetrievalCandidate`：resource_id / resource_type / 通道排名与得分 / rrf_score / rerank_score / match_reasons / visibility / tenant_id / owner_user_id / version / locator / join_paths。融合去重以 resource_id 为准，禁止正文哈希。
- `SchemaJoinPath` / `SchemaJoinEdge`：tables + edges（from/to 四元组字段映射），`source ∈ {foreign_key, business_relation, name_inference}`，`confidence`，`incomplete` 缺口标记。
- `RetrievalTrace`：通道计数/耗时、融合数、图谱补全表、重排方式、embedding 复用统计、总延迟；不得携带查询正文与知识正文。
- `RetrievalConfig`：mode + 各通道参数（BM25 k1/b/top_k/max_docs、RRF k/weights、Graph max_hops、Reranker type、Few-shot、配额）。
- `ContextSelectionResult`：selected/dropped（完整候选 + 原因）/estimated_chars/enum_dictionary/few_shot_examples/protected_tables。

## 4. 通道设计

### 4.1 BM25 稀疏检索（src/knowledge/bm25_retriever.py）

- 标准 Okapi BM25 自实现（k1/b 可配置），进程内倒排索引，不引入新依赖。
- 语料：SchemaManager 快照（表名/字段名/注释/枚举/业务别名）、知识条目（表级/列级/文档）、指标目录（name/code）、长期记忆 SQL 模板问题文本。字段级权重：字段 token 频率按权重放大（表名 3.0、列名 2.5、注释 1.2、正文 1.0，可配置）。
- 分词：共享 `src/knowledge/tokenizer.py`；查询与索引同侧一致。
- 索引边界：按 (tenant_id, datasource, kind) 作用域缓存已构建索引，带版本计数；Schema 发布/知识更新/删除事件显式失效，不逐请求重建。文档数受 `max_docs` 上界约束（超出按更新时间保留最新）。
- 权限：索引构建语料即来自授权过滤组命中的存储条目；检索时逐 filter_group 查询；无跨租户语料。
- 失败语义：BM25 构建失败按 failure_policy(KNOWLEDGE) 决定降级或抛出，与 6.8.2 一致；BM25 无结果 ≠ 后端故障。

### 4.2 Exact Match（src/knowledge/exact_retriever.py)

- 作用域查找表：完整表名、完整字段名、`table.column`、字段别名、指标名称/编码（metric catalog）、枚举值、业务缩写。
- 匹配形态：查询中提取的标识符与引号词面、完整词面等值匹配（大小写归一）；不做无边界子字符串匹配（`id` 不命中所有含 id 词）。
- 结果标记 match_reason（如 `exact_table_name` / `exact_metric_code`），权重参与 RRF。

### 4.3 Dense 复用与请求级向量复用（src/memory/embedding_cache.py + VectorStore 扩展）

- `VectorStore.search` 增加可选 `query_vector` 参数与 `embed_query(text)` 方法；三后端优先使用外部向量，后端不支持时回退文本编码（兼容回退）。
- 请求级缓存：ContextVar 作用域字典，键 (model 指纹, text)；并发同键共享同一 asyncio.Future，取消后清理；统计 encode_calls / reuse_hits / encode_time_ms。不跨请求、不跨权限范围复用检索结果，仅复用向量。
- 接入点：search_knowledge、SchemaManager 语义搜索、LongTermMemoryStore.search（3 可见范围循环共用一次编码）。

### 4.4 RRF 融合（src/knowledge/rank_fusion.py）

- `RRF(d) = Σ w_i / (k + rank_i(d))`，rank 从 1 开始，k 默认 60 可配置，未召回通道贡献 0。
- 去重键 = resource_id；保留每候选通道排名/得分/RRF/最终得分；同分按 resource_id 字典序稳定排序。
- 异构分组：table/column、knowledge、metric、few_shot 分别融合后按 `type_quota` 配额归并，防止 Schema 条目挤掉业务知识。

## 5. Schema Graph 多跳补全（src/knowledge/schema_graph.py）

- 节点=表，边=字段映射（含 target_column；`TableRelation` 扩展 target_column/source/confidence，旧数据缺省回退）。
- 有界 BFS：max_hops 默认 3，多目标表两两求最短路径 + 桥接表；路径按 Σ边置信度、跳数、种子表相关性排序；每对目标最多 max_paths_per_pair 条，扩展表总数受 max_expanded_tables 约束；访问集合防环。
- 无外键库：允许 business_relation（SchemaManager 业务关系/可信 Join 概念），同名推断必须标 name_inference + confidence≤0.4。
- 权限：图仅从当前租户×数据源快照内已授权表构建；跨源/跨租户表不可达。
- 下游保护：补全路径写入相关表候选 `join_paths`，generate_sql 裁剪（select_prompt_tables / _fit_prompt_tables_budget / _prune_prompt_table_columns）必须保路径必需表与其 PK/FK 列；预算不足时在 Prompt 显式标记 JOIN 缺口，禁止输出残缺 JOIN 上下文。

## 6. Reranker 升级（src/knowledge/reranker.py）

- 统一 `Reranker` 协议：`async rank(query, candidates, top_n) -> list`。
- `LightweightReranker` 保留为默认与降级路径（兼容 6.8.9 全部行为与测试）。
- `CrossEncoderReranker`：sentence-transformers（pyproject 已声明 `embeddings` extra）懒加载；本地模型路径配置；默认不下载模型；批量推理；asyncio.to_thread + 超时 + 并发信号量；不可用时降级 Lightweight 并在 trace.rerank_method 记录实际生效方式。
- 重排特征：语义相关性 + 标识符精确命中 + 业务指标/规则优先（沿用 `_knowledge_priority`）+ 同源重复惩罚 + 类型配额 + JOIN 路径完整性加分；不得用规则重排完全覆盖 RRF 排序（RRF 分进入重排特征）。

## 7. 动态 Few-shot（src/knowledge/few_shot_retriever.py）

- 来源：LongTermMemoryStore SQL_TEMPLATE（private/tenant/system 按 ACL）+ 知识库 sql_template 类条目。
- 排序：查询语义相似度（dense 通道得分）+ 表集合重合度 + 字段重合度 + sqlglot AST 结构签名相似度 + 方言一致 + confidence。
- 过滤：TTL/confidence ≥ min、方言兼容、Schema 中不存在的表/字段剔除；每轮 0~max_examples 条，不强制填满；结构签名重复去重。
- 安全：仅当前身份 ACL 内模板；展示前对 SQL 字面量参数化脱敏（字符串/日期字面量 → 占位符）；执行成功 ≠ 语义正确（归档 verified 标记贯穿）；评测集标准 SQL 不得写入检索库（由测试护栏断言）。

## 8. 上下文组装（src/knowledge/context_assembler.py）

- 复用 prompt_budget 动态窗口；SQL Prompt 分段：schema(P0) > 业务规则/指标(P0) > 枚举(P1) > 数据画像(P1) > few_shot(P1) > 补充知识(P2)。
- 枚举只注入最终候选表/字段的枚举，且与 schema 行内枚举去重（同一列一处）；JSON 不得腰斩（枚举按列条目边界截断）；few_shot 与 history SQL 去重；预算不足按优先级移除完整候选并记入 dropped。
- 保留 JOIN 路径必需表/列；引用与来源追踪保留（activated_knowledge 契约不变）。

## 9. 评测（tests/evaluators/hybrid_rag_eval.py + rag_dataset.json）

- 数据集 ≥60 条固定标注样本（case_id/query/datasource/relevant_tables/relevant_columns/required_join_tables/relevant_knowledge_ids/relevant_template_ids/authorized_ids/difficulty/category），调参样本与最终评测样本分离。
- 指标：Table Recall@1/3/5/10、Column Recall@5/10、Knowledge Recall@K、MRR、NDCG@K、Join Path Coverage、Schema 完整召回率、Few-shot Hit Rate、Unauthorized Retrieval Rate、平均上下文 Token、Embedding 调用次数、P50/P95 延迟（冷/预热）。
- 消融组 A~G：baseline / dense only / bm25 only / D(+exact+RRF) / E(+graph) / F(+rerank) / G(+few-shot+上下文)；同一语料、同一查询集、同一权限条件、同一模型配置；Fake Embedding 与真实本地 Embedding 结果分开报告。
- 运行：`python -m tests.evaluators.hybrid_rag_eval --dataset tests/evaluators/rag_dataset.json --modes ...`，报告落 docs/（脱敏：不含查询正文与知识正文）。

## 10. 配置

`src/config.py` 新增（沿用 sql_profiling_* 格式，热生效白名单登记）：

- `retrieval_mode`（baseline/hybrid_rrf/hybrid_rrf_graph/hybrid_rrf_graph_rerank/full，默认 baseline 兼容）
- `retrieval_bm25_k1` / `retrieval_bm25_b` / `retrieval_bm25_top_k` / `retrieval_bm25_max_docs`
- `retrieval_exact_top_k` / `retrieval_rrf_k` / `retrieval_dense_top_k`
- `retrieval_graph_max_hops` / `retrieval_graph_max_expanded_tables`
- `retrieval_reranker_type`（lightweight/cross_encoder）/ `retrieval_reranker_model_path` / `retrieval_reranker_top_n`
- `retrieval_few_shot_max` / `retrieval_few_shot_min_confidence`
- `retrieval_embedding_reuse_enabled`

`config/app.example.yaml` 登记全部新键及用途注释。

## 11. 安全红线

1. 三通道逐 filter_group 下推 + 候选层 `is_authorized_in` 复核，未授权召回数必须为 0。
2. 权限变更/知识删除/版本更新必须失效 BM25 与向量缓存（复用 spec/61 §6 版本钩子与 SchemaManager 刷新边界）。
3. super_admin 只召回 system 的既有设计不变；`KnowledgeBackendUnavailable` 语义不变；fail-open 默认、fail-closed 显式。
4. 日志与评测报告不输出查询正文/知识正文/完整 SQL/凭证（复用现有断言护栏）。
5. Few-shot 脱敏参数化后才可入 Prompt；跨用户私有模板不可见。

## 12.5 实现状态与评测结论（2026-12-15）

§1~§11 已全部实现并通过测试；消融结论（71 条标注样本，Fake Embedding，报告 docs/eval/hybrid_rag_report.md）：

| 组 | Table R@5 | NDCG@10 | Join 桥接命中 | 越权率 |
|----|-----------|---------|--------------|--------|
| A baseline | 0.7804 | 0.7300 | 0 | 0 |
| B Dense Only | 0.6323 | 0.5785 | 0 | 0 |
| C BM25 Only | 0.8571 | 0.7610 | 0 | 0 |
| D +Exact+RRF | 0.8571 | 0.7610 | 0 | 0 |
| E +Graph | 0.9524 | 0.8070 | 1.0 | 0 |
| F +Reranker | 0.9524 | 0.8199 | 1.0 | 0 |
| G full | 0.9524 | 0.8199 | 1.0 | 0 |

- Graph 补全是最大贡献项（join_miss 10→0）；Reranker 以 RRF 主导特征取得 NDCG/MRR/R@1 增量。
- 遗留：真实嵌入模型复核（`--real-embedding` 就绪）、Cross-Encoder 真实推理、stale 索引失效评测闭环。

## 12.2 第二轮修复记录（2026-12-15，评测科学性与业务接入）

| 问题 | 修复 |
|------|------|
| 评测分组未隔离（bm25_only 与 hybrid_rrf 通道调用完全相同） | 运行器通道开关 channels+use_rrf，bm25_only 的 Dense/Exact/Embedding 调用为 0；报告输出每组通道调用计数 |
| 跨实验缓存污染（86% 复用率不可信） | 每组独立 EmbeddingStats + 每案例独立请求缓存；四口径计数（doc/query/请求内复用/跨请求）；无 Dense 组复用率标 N/A；冷/预热延迟分离；--shuffle-seed 顺序无关验证 |
| 请求级缓存未接入业务入口 | chat.py 非流式 + SSE 生成器作用域包裹；嵌套作用域复用；baseline search_knowledge 三范围循环共用一次编码（同请求 12→1 次编码） |
| BM25 索引失效（schema 语料指纹不含内容） | 指纹改为 doc_id+version+content_hash；配置哈希入缓存键；原子替换/失败保留旧索引；>5M 字符指纹转线程池 |
| BM25/Exact 重复拉取语料（get_by_filter 2N→N） | 请求内按过滤组缓存语料快照（键含完整权限字段），BM25/Exact 共享不可变 tuple |
| 评测逻辑与业务实现不一致 | 删除本地复刻（RRF/Exact/BFS/配额组装），接线真实 rank_fusion/SchemaGraph/ExactRetriever/ContextAssembler/FewShotRetriever/select_prompt_tables；Baseline 标注为对拍验证的冻结复刻；新增阶段二 prompt_injection 指标与 >30 表大规模变体 |
| Fake 嵌入冒充真实推理 | 运行器真实嵌入改为生产同源 embedding_backend.load_embed_fn（完整 tokenizer→ONNX→mean pooling→L2），报告标注模型名/维度/后端；不可用时如实禁用 |

真实模型验收（2026-12-15）：models/all-MiniLM-L6-v2（all-MiniLM-L6-v2 ONNX，384 维，onnxruntime CPU，生产同源管线）。
A~G 全量消融已用真实模型重跑（docs/eval/hybrid_rag_real_embedding_report.md，fake_embedding=false）：
dense_only R@5=0.2778（英文模型对中文接近噪声，如实披露）→ bm25_only 0.7937 → hybrid_rrf 0.8016 → +graph 0.8730 → +rerank 0.8730/NDCG 0.7478；
通道调用计数验证隔离（bm25_only 的 dense/exact/embedding 全 0）。

## 11.1 配置操作指南

| 操作 | 方法 | 是否需要重启 |
|------|------|-------------|
| 启用完整 Hybrid RAG | config/app.yaml 设 `retrieval_mode: full` | 否（热生效） |
| 切换检索模式 | 同上，取值 baseline/hybrid_rrf/hybrid_rrf_graph/hybrid_rrf_graph_rerank/full | 否（热生效） |
| 回退 baseline | `retrieval_mode: baseline`（默认值） | 否（热生效） |
| 启用真实重排 | `retrieval_reranker_type: cross_encoder` + `retrieval_reranker_model_path` 指向本地模型目录 | 否；模型缺失自动降级 Lightweight |
| 关闭请求级向量复用 | `retrieval_embedding_reuse_enabled: false` | 否；行为回到逐调用编码 |
| 确认当前生效模式 | 日志检索「混合检索运行时已重建」（mode 字段）；或观察 retrieve_schema 日志的 join_paths/混合筛选字段；API 侧以检索响应 metadata.channel_ranks 是否存在为准 | — |

热生效原理：retrieval_* 前缀在 src/runtime/settings.py LIVE_FIELDS 白名单中，数据库运行时配置覆盖后下一次请求即生效；文件 config/app.yaml 的修改在进程重启后生效（该文件非热更新源）。模式非法值自动回退 baseline 并告警。

## 12.6 最终收尾记录（2026-12-15，第三轮验收）

1. **Baseline 等价性彻底修复**：评测 BaselineModeRunner 从「线性融合冻结复刻（缺 rerank_evidence）」改为**直接调用真实 src.knowledge.retrieval.search_knowledge baseline 分支**（零复刻），71 条样本原始顺序全量对拍：Top-1/Top-5/Top-10/Top-20 集合/第一张候选表一致率全部 = 1.0。评测边界明确声明：等价性证明范围 = 知识检索阶段；Schema 筛选阶段 baseline 未纳入对拍。
   重要更正：修复前复刻 baseline 曾给出 Table R@5=0.8810 的虚高数值；真实旧检索（含 rerank_evidence）在中文+Fake 嵌入下 R@5=0.4259、NDCG@10=0.4361——旧版 baseline 弱于此前认知，Hybrid RAG 的真实提升幅度更大（R@5 0.4259→0.9524）。
2. **大规模 Schema 评测边界完善**：40 张干扰表（中性命名，零特殊规则）纳入初始语料真实参与 BM25/Dense/Exact/RRF 检索竞争，并进入 Schema 快照调用真实 SchemaManager._filter_relevant_tables（>30 表判定 71/71 触发）。表规模流转：初始 51.35 → 检索召回 7.32 → SchemaManager 筛选后 21.17 → 最终注入 21.17；误删必要表/桥接表=0；失败归因四分（recall_miss/schema_filter_drop/trimming_drop/none）。边界：生产编排的缓存/内省来源未模拟，评测证明 Schema 筛选+上下文裁剪两阶段在真实实现下的效果，不声称完整生产等价。
3. **代码质量审查 14 项**：修复 7 处（IndexedFieldCompatible 冗余间接层删除、_run_channels 取消时孤儿任务兜底 cancel、exact_retriever 词面上限前置、5 处静默降级补 debug 留痕）；16 个 retrieval_* 配置键全部确认有消费方且热生效；无测试逻辑污染生产代码、无硬编码样本答案、日志零敏感正文。
4. **报告区分**：archive_pre_fix_*（废弃横幅，二轮修复前失效数据）／hybrid_rag_report.*（正式 Fake 回归基线）／hybrid_rag_real_embedding_report.*（正式真实模型报告）。

## 12. 兼容与回退

- baseline 模式行为与升级前逐字节一致（回归测试守线）。
- `TableRelation.target_column` 等新字段全部可选，旧缓存缺失时回退 join_key 单列（`datasource_cache._CACHE_VERSION` bump 触发全量刷新）。
- 新模式任一通道失败按现有故障策略降级（BM25/Exact 失败退 Dense-only 融合；Cross-Encoder 不可用退 Lightweight）。
- 快速回退方式：配置 `retrieval_mode: baseline`。
