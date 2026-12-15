# 6. 知识库管理

## 6. 知识库管理 (knowledge/) `[P0:14 P1:10 P2:4 P3:1]`

### 6.1 Schema 缓存管理

| # | 功能 | 文件 | 描述 | 状态 |
|---|------|------|------|------|
| 6.1.1 | SchemaManager 类 | `src/knowledge/schema_manager.py` | 三级回退并实际使用配置的本地 ONNX 模型目录，后端异常记录完整日志 | 单测完成 |
| 6.1.2 | get_or_fetch_schema() | 同上 | Schema 获取的主入口，包装完整三级回退逻辑并贯穿显式租户隔离 | 单测完成 |
| 6.1.3 | _query_cache() | 同上 | 查 ChromaDB 缓存，检查 TTL 是否过期 | 开发完成 |
| 6.1.4 | _find_uncached() | 同上 | 找出哪些表尚未缓存或已过期 → 合并为 _any_expired() | 开发完成 |
| 6.1.5 | _load_from_docs() | 同上 | 从 docs/metrics/ 目录加载 Markdown 文档 → 通过 DocLoader 实现 | 开发完成 |
| 6.1.6 | _introspect_from_db() | 同上 | DB 系统表自动拉取，生成表级 + 字段级双粒度索引 | 开发完成 |
| 6.1.7 | _upsert_to_cache() | 同上 | KnowledgeEntry 写入 ChromaDB | 开发完成 |
| 6.1.8 | _build_snapshot() | 同上 | 将所有 KnowledgeEntry 组装为 SchemaSnapshot | 开发完成 |
| 6.1.9 | _format_table_summary() | 同上 | 格式化为表级描述文本 | 开发完成 |
| 6.1.10 | _format_column_detail() | 同上 | 格式化为字段级描述文本 | 开发完成 |
| 6.1.11 | _execute_metadata_query() | 同上 | 执行元数据查询 → 通过 introspect_database() 间接实现 | 开发完成 |
| 6.1.12 | 连接身份指纹 | `src/knowledge/datasource_cache.py` | 按规范化连接信息生成稳定指纹，不含用户/会话/显示名称 | 单测完成 | P1 |
| 6.1.13 | LocalDatasourceCache | 同上 | JSON 持久化、TTL 校验、损坏文件隔离和原子替换 | 单测完成 | P1 |
| 6.1.14 | RedisDatasourceCache | 同上 | Redis `GET/SET EX/DELETE` 多实例共享缓存 | 单测完成 | P1 |
| 6.1.15 | SchemaManager 共享缓存接入 | `src/knowledge/schema_manager.py` | 同连接跨用户/别名复用，精确命中不重复向量化，缓存失败降级实时内省 | 单测完成 | P1 |

### 6.2 知识条目

| # | 功能 | 文件 | 描述 | 状态 |
|---|------|------|------|------|
| 6.2.1 | KnowledgeSource Enum | `src/knowledge/models.py` | MANUAL_DOC / ORM_MODEL / DB_COMMENT / AUTO_INTROSPECT / USER_CORRECTION / SYSTEM_WARNING | 开发完成 |
| 6.2.2 | KnowledgeEntry dataclass | 同上 | id / content / source / table_name / column_name / category / tags / created_at / ttl / metadata | 开发完成 |
| 6.2.3 | 知识优先级判断 | 同上 | MANUAL_DOC > USER_CORRECTION > ORM_MODEL > DB_COMMENT > AUTO_INTROSPECT | 开发完成 |


### 6.3 业务规则存储

| # | 功能 | 文件 | 描述 | 状态 |
|---|------|------|------|------|
| 6.3.1 | BusinessRuleStore 类 | `src/knowledge/business_rules.py` | 业务规则存储: metric / filter / enum / period | 开发完成 |
| 6.3.2 | initialize() | 同上 | 启动时扫描 docs/metrics/ 目录，通过 DocLoader 索引 | 开发完成 |
| 6.3.3 | search_business_rules() | 同上 | 向量检索 Top-K 条相关规则（过滤 category="business_rule"） | 开发完成 |
| 6.3.4 | _index_metric_doc() | → `doc_loader.py` | Markdown 解析/切片/写入 → DocLoader.scan_and_load() 实现 | 开发完成 |
| 6.3.5 | _split_by_headings() | → `doc_loader.py` | 按 Markdown 标题拆分 → DocLoader._split_by_headings() | 开发完成 |
| 6.3.6 | _extract_metric_tags() | → `doc_loader.py` | 标签提取 → YAML frontmatter tags 字段 | 开发完成 |

### 6.4 缓存刷新

| # | 功能 | 文件 | 描述 | 状态 |
|---|------|------|------|------|
| 6.4.1 | CacheRefresher 类 | `src/knowledge/cache_refresher.py` | 绑定应用生命周期，按 tenant_id+datasource 隔离周期轮询、锁和内存指纹 | 单测完成 |
| 6.4.2 | refresh_expired() | 同上 | 按租户批量清理过期 AUTO_INTROSPECT 条目并以显式身份主动重载数据源 | 单测完成 |
| 6.4.3 | refresh_on_schema_change() | 同上 | 对租户内规范化实时 Schema 计算稳定指纹，DDL 变化时复用快照刷新 | 单测完成 |
| 6.4.4 | DDL 触发器/CDC 集成 (远期) | 同上 | 接入数据库原生 DDL 变更通知 | 待开发 | P3 |
| 6.4.5 | Redis 分布式锁 | 同上 | SET NX EX 租约和令牌校验释放，防止多实例重复刷新同一数据源 | 单测完成 | P1 |
| 6.4.6 | 表结构定时同步默认关闭 | `src/config.py`、`.env.example`、`config/app.example.yaml` | 2026-11-19 用户要求「这个定时任务取消掉吧，只要手动点击同步就行了」：`schema_cache_refresh_enabled` 默认由 true 改为 false，后台不再每小时全量同步所有数据源的表结构（数据源连不上时每轮都报错）；手动「同步表结构」、排队调度与已发布快照的读取不变；确需定时同步时显式设为 true（设计见 spec/37「表结构同步」） | 单测完成（新增 3 项：关闭时不建服务不登记资源、代码默认值为关闭、两份配置模板与默认值一致） | P1 |

### 6.5 枚举值发现

| # | 功能 | 文件 | 描述 | 状态 |
|---|------|------|------|------|
| 6.5.1 | auto_discover_enum_values() | `src/knowledge/enum_discovery.py` | 表/列按目标方言安全引用，绑定 LIMIT 后采样低基数枚举值 | 单测完成 |
| 6.5.2 | is_low_cardinality_candidate() | 同上 | 唯一值 ≤ 20 → 可能是枚举 | 开发完成 |
| 6.5.3 | TTL 设置 | 同上 | 枚举值 TTL=1天 (比表结构变化快) | 开发完成 |

### 6.6 文档加载器

| # | 功能 | 文件 | 描述 | 状态 |
|---|------|------|------|------|
| 6.6.1 | Markdown 文档扫描 | `src/knowledge/doc_loader.py` | 递归扫描 docs/metrics/ 目录下所有 *.md 文件 | 开发完成 |
| 6.6.2 | YAML frontmatter 解析 | 同上 | 解析 Markdown 文件中的 YAML 元数据 (tags / category / tables) | 开发完成 |
| 6.6.3 | 按标题切片 | 同上 | 按 ## 将文档拆分为独立索引单元 | 开发完成 |
| 6.6.4 | ChromaDB 批量写入 | 同上 | Document 列表写入 ChromaDB collection | 开发完成 |

### 6.7 文档解析与异步上传（新增）

| # | 功能 | 文件 | 描述 | 状态 | 优先级 |
|---|------|------|------|------|--------|
| 6.7.1 | 多格式解析 | `src/knowledge/doc_parser.py`、`src/knowledge/document_assets.py` | PDF (PyPDF2) / Word / TXT / MD 文本提取，并保留页码、段落、标题和表格定位 | 单测完成 | P2 |
| 6.7.2 | 智能分块引擎 | 同上 | 4 种策略 + 重叠 + 最小块配置；修正 `### 表:` 数据字典的策略优先级，新增超长块写入前兜底切分 | 单测完成 | P2 |
| 6.7.3 | 异步上传任务 | `src/knowledge/upload_manager.py` | 有界 UploadTask 状态 + 终态 TTL 清理 + asyncio 后台 VectorStore 写入 | 单测完成 | P2 |
| 6.7.4 | 上传/查询 API | `src/api/routes.py` | POST upload + GET status + GET content + GET raw | 开发完成 | P2 |
| 6.7.5 | 删除保护 | 同上 | 系统条目/文档禁止删除 | 开发完成 | P2 |

### 6.8 知识治理与证据契约（Phase A）

| # | 功能 | 文件 | 描述 | 状态 | 优先级 |
|---|------|------|------|------|--------|
| 6.8.1 | build_knowledge_filters() | `src/knowledge/retrieval.py` | 统一 tenant/visibility/datasource/category/asset 过滤 | 单测完成 | P0 |
| 6.8.2 | search_knowledge() | 同上 | VectorStore 安全检索并转换为 Evidence/Citation | 单测完成 | P0 |
| 6.8.3 | DataAsset/Evidence 契约 | `src/knowledge/asset_models.py` | 统一资产、证据、分析计划和产物模型 | 单测完成 | P0 |
| 6.8.4 | KnowledgeEntry 来源版本 | `src/knowledge/models.py` | checksum/版本/页码或 Sheet 定位/embedding 版本 | 单测完成 | P1 |
| 6.8.5 | 上传 VectorStore 收口 | `src/knowledge/upload_manager.py` | 上传写入统一走 VectorStore，不访问 Chroma 私有对象 | 单测完成 | P0 |
| 6.8.6 | 知识管理 API VectorStore 收口 | `src/api/routes.py` | 列表/删除保留 ACL；磁盘回退使用 realpath/commonpath，内部异常响应脱敏 | 单测完成 | P0 |
| 6.8.7 | 混合召回 | `src/knowledge/retrieval.py` | 向量召回与正文/字段关键词精确匹配融合，保持同一 ACL 过滤 | 单测完成 | P1 |
| 6.8.8 | 可信知识与外部内容分层 | `src/knowledge/content_safety.py`、`src/graph/nodes/retrieve_schema.py` | 已审核知识库作为业务规则/指标口径上下文；附件、网页保持不可信隔离；任何内容不得改变系统安全、权限或工具边界 | 单测完成 | P0 |
| 6.8.9 | LightweightReranker | `src/knowledge/reranker.py` | 对向量/关键词候选按字段精确度、来源多样性和相似度做确定性重排 | 单测完成 | P1 |
| 6.8.10 | RetrievalEvaluation | `src/knowledge/retrieval_eval.py` | 计算 Recall@K、MRR、引用命中率和租户越权召回指标 | 单测完成 | P1 |

### 6.9 三范围知识与标签治理

| # | 功能 | 文件 | 描述 | 状态 | 优先级 |
|---|------|------|------|------|--------|
| 6.9.1 | KnowledgeScope 权限模型 | `src/knowledge/governance.py` | system/tenant/private 三范围读写授权，区分 super_admin 与 tenant_admin | 单测完成 | P0 |
| 6.9.2 | KnowledgeTagStore | `src/knowledge/tag_store.py` | 全局/个人标签持久化、搜索、创建、停用与提升 | 单测完成 | P1 |
| 6.9.3 | 标签初始化 | `migrations/003_knowledge_governance.sql` | 初始化知识类型和数据库技术标签，不预置业务领域标签 | 单测完成 | P1 |
| 6.9.4 | 多范围安全检索 | `src/knowledge/retrieval.py` | system + 当前租户 tenant + 当前用户 private 分范围召回、去重与重排 | 单测完成 | P0 |
| 6.9.5 | 范围化文档上传 | `src/knowledge/upload_manager.py`、`file_store.py` | 上传范围、数据源绑定、多标签 metadata 与文件 ACL | 单测完成 | P0 |
| 6.9.6 | 系统知识目录扫描 | `src/knowledge/system_scanner.py` | SYSTEM_KNOWLEDGE_DIRS 启动扫描、checksum 幂等摄取 | 单测完成 | P1 |

### 6.10 知识库管理页治理（spec/44）

| # | 功能 | 文件 | 描述 | 状态 | 优先级 |
|---|------|------|------|------|--------|
| 6.10.1 | 管理视角可见范围 | `src/knowledge/retrieval.py` | build_admin_visible_filters：超管含 system，非超管默认仅 tenant+private | 单测完成 | P1 |
| 6.10.2 | 系统知识只读查看 | `src/api/routes/knowledge.py` | include_system 放宽可见性但不放宽删除权，非超管删除恒 403 | 单测完成 | P1 |
| 6.10.3 | 来源分层展示 | 同上 | entry_kind：document/introspect/all；长期记忆条目全档位排除 | 单测完成 | P1 |
| 6.10.4 | 创建人展示 | 同上 | owner_username 批量映射只查当前页；兼容 tenant 范围的 uploaded_by_user_id 键（原为只写不读） | 单测完成 | P2 |
| 6.10.5 | 删除权限一致性 | 同上 | 列表 can_delete 与删除接口共用 visibility 默认值（失败关闭） | 单测完成 | P1 |
| 6.10.6 | 列表查询缓存 | `src/knowledge/management_cache.py` | 按身份与筛选的 TTL 缓存，键含 include_system，写操作按租户失效 | 单测完成 | P1 |
| 6.10.7 | 授权判定组合缓存 | `src/api/routes/knowledge.py` | 同组合条目共用一次判定，实测 6330 条从 2.43s 降至 1.2ms | 单测完成 | P1 |

### 6.11 结构化混合检索 Hybrid RAG（spec/62）

| # | 功能 | 文件 | 描述 | 状态 | 优先级 |
|---|------|------|------|------|--------|
| 6.11.1 | 检索数据契约 | `src/knowledge/retrieval_contracts.py` | RetrievalQuery/Candidate/Result/Trace/Config/SchemaJoinPath/ContextSelectionResult Pydantic 契约与五种逻辑模式 | 单测完成 | P1 |
| 6.11.2 | 共享分词器 | `src/knowledge/tokenizer.py` | snake_case/camelCase/数字拆分、完整标识符保留、中文二元组 | 单测完成 | P1 |
| 6.11.3 | BM25 稀疏检索通道 | `src/knowledge/bm25_retriever.py` | 自实现 Okapi BM25、字段级权重、作用域倒排索引、版本失效与独立召回 | 单测完成 | P1 |
| 6.11.4 | Exact Match 通道 | `src/knowledge/exact_retriever.py` | 表名/字段/table.column/指标编码/枚举/缩写词面精确召回与匹配原因 | 单测完成 | P1 |
| 6.11.5 | RRF 排名融合 | `src/knowledge/rank_fusion.py` | 标准 RRF 公式、通道权重、resource_id 去重、稳定排序、异构分组配额 | 单测完成 | P1 |
| 6.11.6 | Schema Graph 多跳补全 | `src/knowledge/schema_graph.py` | 有界 BFS（≤3 跳）、桥接表补全、置信度排序、防环、授权边界 | 单测完成 | P1 |
| 6.11.7 | FK 字段映射扩展 | `src/datasource/schema_snapshot.py`、`src/datasource/introspection.py`、`src/knowledge/schema_manager.py` | TableRelation 增加 target_column/source/confidence，内省回填目标列，缓存版本升级 | 单测完成 | P1 |
| 6.11.8 | 统一 Reranker 接口 | `src/knowledge/reranker.py` | Lightweight 保留为默认与降级；CrossEncoder 可选（本地路径、超时、降级、trace 记录） | 单测完成 | P2 |
| 6.11.9 | 请求级向量复用 | `src/memory/embedding_cache.py`、`src/memory/vector_store*.py` | search 支持 query_vector 与 embed_query；请求级任务复用与统计；三后端兼容回退 | 单测完成 | P1 |
| 6.11.10 | 混合检索编排器 | `src/knowledge/hybrid_retriever.py` | 多通道并行→RRF→Graph→Rerank 编排与模式切换，接入 search_knowledge 与 Schema 筛选 | 单测完成 | P1 |
| 6.11.11 | 动态 Few-shot 检索 | `src/knowledge/few_shot_retriever.py` | 历史 SQL 模板多特征排序、AST 去重、方言/Schema 过滤、脱敏参数化 | 单测完成 | P1 |
| 6.11.12 | 检索配置项 | `src/config.py`、`config/app.example.yaml` | retrieval_* 配置族与热生效白名单登记，默认 baseline | 单测完成 | P1 |
| 6.11.13 | 上下文组装器 | `src/knowledge/context_assembler.py` | 分类型优先级选择、枚举按候选表过滤与去重、完整候选裁剪、JOIN 保护 | 单测完成 | P1 |

### 2026-09-13 销售事实表检索回归

- 真实促销深挖问题含“销售”但不含“订单”，语义候选漏掉已存在的 `retail_orders`。正式 Schema API 已核验该表及 `net_amount`；词面兜底为“销售”增加 `order` 片段，只从已有授权候选补回，不扩大数据源或绕过权限。
- 新增正常、空集合和无关表隔离回归，schema_manager 相关 37 项通过；原任务重跑已取得促销单元数据，但缺促销窗口/基期时仍明确不可计算提升和回落，不能把检索修复等同于业务关系已建立。

### 模块收尾

模块功能点共 70 项，已完成 69 项，待开发 1 项。

待开发项说明：

| 功能点 | 不开发原因 | 可开发条件 | 预计开发时机 |
|--------|------------|------------|--------------|
| 6.4.4 DDL 触发器/CDC 集成 | 用户于 2026-09-06 明确暂缓变更通知 | 用户重新启用本项，选定 CDC 平台并明确各数据源授权方式 | 后续生产实时元数据阶段，本轮不开发 |

6.11（结构化混合检索 Hybrid RAG，spec/62）13 项全部单测完成；第三轮收尾（2026-12-15）完成：Baseline 评测改直调真实 search_knowledge（71 条对拍全 1.0）、大规模变体干扰表参与检索+真实 SchemaManager 筛选、代码质量审查 14 项修复 7 处、验收测试补缺 32 项（五模式/三方言/越权/超时清理）；第二轮修复（2026-12-15）补齐：评测分组隔离与组独立缓存、业务入口 Embedding 作用域（chat/SSE）、BM25 内容指纹失效、语料请求内复用（get_by_filter 2N→N）、评测层接线真实业务模块与阶段二 Prompt 注入指标；真实模型验收已完成（all-MiniLM-L6-v2 ONNX 384 维，A~G 消融真实嵌入重跑）。真实模型验收遗留：
- Cross-Encoder 真实推理评测（sentence-transformers extra 安装 + 本地模型部署后接入，当前降级路径已被单测覆盖）
- 真实 LLM 服务在线的端到端 API 验收（本地无 LLM 服务，聊天链路验收需 Fake LLM 或部署本地模型）
- 真实本地嵌入模型下的端到端复核（评测运行器 `--real-embedding` 就绪，模型目录未配置）

---
