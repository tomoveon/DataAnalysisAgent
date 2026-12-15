"""4.3 retrieve_schema Node — 通过 SchemaManager 三级回退获取表结构。"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from src.graph.state import AnalysisState
from src.logging_config import get_logger

logger = get_logger(__name__)


class KnowledgeContext(str):
    """带结构化来源摘要的知识上下文字符串，兼容旧的字符串调用方。"""

    # 方法作用：创建可直接拼接到 Prompt 的知识文本并附带命中来源摘要。
    # Args: cls - KnowledgeContext 类型；text - 已渲染知识文本；sources - 来源摘要列表。
    # Returns: 可按 str 使用且暴露 sources 属性的上下文实例。
    def __new__(cls, text: str, sources: list[dict]) -> KnowledgeContext:
        value = str.__new__(cls, text)
        value.sources = list(sources)
        return value


async def retrieve_schema_node(state: AnalysisState) -> dict:
    from src.graph.context import read_contexts, resolve_request_identity

    contexts = read_contexts(state)
    _start = time.monotonic()
    logger.debug("节点开始", node="retrieve_schema")
    datasource_name = contexts.routing.datasource
    tenant_id, _ = resolve_request_identity(state)
    schema = state.get("resolved_schema")
    join_paths: list[dict] = []

    if schema is None:
        try:
            from src.knowledge.schema_manager import get_schema_manager
            manager = get_schema_manager()
            schema = await manager.get_or_fetch_schema(
                datasource_name,
                user_query=contexts.request.user_query,
                tenant_id=tenant_id,
            )
            tables_count = len(schema.tables) if schema else 0
            logger.info("Schema 检索成功", tables=tables_count)
            if tables_count == 0:
                schema = None
        except Exception as e:
            logger.warning("Schema 检索失败", error=str(e), exc_info=True)
            schema = None
        # 混合筛选产出的多跳 JOIN 路径（spec/62）：与 get_or_fetch_schema 同任务读取。
        if schema is not None:
            try:
                from src.knowledge.schema_manager import get_request_join_paths

                join_paths = [path.model_dump() for path in get_request_join_paths()]
            except Exception as exc:
                logger.debug("JOIN 路径读取失败，忽略", error=type(exc).__name__)
                join_paths = []
        if schema is None:
            try:
                from src.datasource.registry import get_registry
                ds = await get_registry().resolve_or_none(
                    datasource_name,
                    tenant_id=tenant_id,
                )
                if ds:
                    # 尝试从 Registry 获取已缓存的 schema
                    if ds.schema:
                        schema = ds.schema
                        logger.info("Schema 从 Registry 缓存获取", tables=len(schema.tables))
                    else:
                        # 缓存无数据 → 直接内省
                        import sqlalchemy as sa

                        from src.datasource.introspection import introspect_database

                        async def _exec(ds_cfg, sql, params):
                            async with ds_cfg.engine.connect() as c:
                                r = await c.execute(sa.text(sql), params)
                                return [dict(row._mapping) for row in r]
                        ds.schema = await introspect_database(ds, _exec)
                        schema = ds.schema
                        logger.info("Schema 从实时内省获取", tables=len(schema.tables))
            except Exception as exc:
                logger.warning(
                    "Schema Registry 回退失败",
                    datasource=datasource_name,
                    error=str(exc),
                    exc_info=True,
                )

    # 从 Registry 获取当前数据源的方言
    # 注意：不信任 state 中缓存的旧 dialect（切换数据源时可能过时）
    dialect = ""
    try:
        from src.datasource.registry import get_registry
        ds = await get_registry().resolve_or_none(
            datasource_name,
            tenant_id=tenant_id,
        )
        if ds:
            dialect = ds.dialect
    except Exception as exc:
        logger.warning(
            "数据源方言解析失败，使用状态回退",
            datasource=datasource_name,
            error=str(exc),
            exc_info=True,
        )
    if not dialect:
        dialect = contexts.execution.dialect or "clickhouse"

    tables = schema.tables if schema else []
    logger.info("Schema 检索完成", table_count=len(tables),
                table_names=[t.name for t in tables] if tables else [],
                dialect=dialect)

    # 多轮对话：优先从 messages 复原（保证持久化），回退到 conversation_history
    history = list(state.get("conversation_history", []) or [])
    if not history:
        msgs = state.get("messages", []) or []
        for msg in msgs:
            if hasattr(msg, 'content') and msg.content:
                role = 'user' if msg.__class__.__name__ == 'HumanMessage' else 'assistant'
                history.append({
                    "turn_id": len(history) + 1,
                    "user_query": msg.content if role == 'user' else '',
                    "generated_sql": '',
                    "execution_success": True,
                    "chart_type": '',
                    "analysis_summary": msg.content if role == 'assistant' else '',
                })
        if history:
            logger.info("对话历史从 messages 复原", turns=len(history))

    logger.debug("节点完成", node="retrieve_schema", elapsed_ms=round((time.monotonic() - _start) * 1000))

    # 知识库加载策略：只要可能走 SQL 生成就加载，只有闲聊跳过
    #   - 非 chat 意图 → 加载（表结构/业务规则/函数手册来自知识库）
    #   - retry > 0 → 加载（SQL 执行失败，参考知识库修正）
    #   - chat 意图且非 retry → 跳过（无需 SQL，省延迟）
    intent = contexts.routing.intent
    retry_count = contexts.execution.retry_count
    skip_intents = {"chat"}

    should_load = intent not in skip_intents or retry_count > 0
    knowledge_result = await _load_knowledge_context(
        datasource_name,
        contexts.request.user_query,
    ) if should_load else ""
    knowledge_text = str(knowledge_result or "")
    knowledge_sources = list(getattr(knowledge_result, "sources", []) or [])
    if "@metric(" in contexts.request.user_query:
        from src.knowledge.metric_catalog import resolve_metric_references
        from src.security.tenant_policy import RequestIdentity

        effective_tenant, effective_user = resolve_request_identity(state)
        metric_text, metric_sources = await resolve_metric_references(
            contexts.request.user_query, datasource_name,
            RequestIdentity(tenant_id=effective_tenant, user_id=effective_user, role=contexts.request.user_role),
        )
        knowledge_text = "\n".join(section for section in (knowledge_text, metric_text) if section)
        knowledge_sources.extend(metric_sources)
    if not should_load:
        logger.debug("知识库跳过（chat 意图无需 SQL）", datasource=datasource_name)

    enum_dictionary = await _load_enum_dictionary(datasource_name, tables)
    raw_business_rules = list(getattr(schema, "business_rules", []) or []) if schema else []
    business_rules_text = "\n".join(
        str(rule.get("content", "") if isinstance(rule, dict) else rule).strip()
        for rule in raw_business_rules
        if str(rule.get("content", "") if isinstance(rule, dict) else rule).strip()
    )
    few_shot_examples = list(getattr(schema, "sql_templates", []) or []) if schema else []
    # 动态 Few-shot（spec/62 任务 7）：full 模式下从长期记忆检索经过验证的历史 SQL 示例。
    if schema is None:
        join_paths = list(state.get("schema_join_paths", []) or [])
    try:
        from src.config import get_settings

        retrieval_mode = str(getattr(get_settings(), "retrieval_mode", "baseline") or "baseline")
    except Exception as exc:
        # 降级路径必须留痕：配置读取失败时回退 baseline（不做动态 Few-shot）。
        logger.debug("检索模式读取失败，回退 baseline", error=type(exc).__name__)
        retrieval_mode = "baseline"
    if retrieval_mode == "full" and should_load:
        few_shot_examples = await _load_dynamic_few_shot(
            state,
            contexts,
            datasource_name,
            dialect,
            tables,
            tenant_id,
        )
    memory_text = str(state.get("long_term_memories_text", "") or "").strip()
    merged_context = "\n\n---\n\n".join(
        # 业务知识是当前问题的 grounding，必须先于可选长期记忆进入有限预算。
        section for section in (knowledge_text.strip(), memory_text) if section
    )
    result = {
        "dialect": dialect,
        "resolved_schema": schema,
        "relevant_tables": [
            {"name": t.name, "description": t.description,
             "columns": [{"name": c.name, "type": c.type, "comment": c.comment,
                          "is_indexed": getattr(c, "is_indexed", False),
                          "is_primary_key": getattr(c, "is_primary_key", False),
                          "is_nullable": getattr(c, "is_nullable", True),
                          # 文本日期列的值格式：供校验层比对 TO_DATE 格式串（ORA-01830/01840）
                          "value_format": getattr(c, "value_format", "") or "",
                          "enum_values": getattr(c, "enum_values", []) or
                          enum_dictionary.get(f"{t.name}.{c.name}", []) or
                          enum_dictionary.get(c.name, [])}
                         for c in t.columns],
             "indexes": [{"columns": idx.columns, "unique": idx.unique}
                         for idx in (getattr(t, "indexes", []) or [])],
             "relations": [{
                 "target_table": relation.target_table,
                 "join_key": relation.join_key,
                 "relation_type": relation.relation_type,
                 "target_column": getattr(relation, "target_column", "") or "",
                 "source": getattr(relation, "source", "foreign_key") or "foreign_key",
                 "confidence": float(getattr(relation, "confidence", 1.0) or 1.0),
             } for relation in (getattr(t, "relations", []) or [])],
             "row_count_estimate": getattr(t, "row_count_estimate", 0),
             "partition_key": getattr(t, "partition_key", "")}
            for t in tables
        ],
        "few_shot_examples": few_shot_examples[:5],
        "business_rules_text": business_rules_text,
        "enum_dictionary": enum_dictionary,
        "schema_join_paths": join_paths,
        "long_term_memories_text": merged_context,
        "activated_knowledge": knowledge_sources,
        "conversation_history": history,
    }
    from src.graph.skill_activation import activate_skills

    result.update(activate_skills({**state, **result}, [table.name for table in tables]))
    from src.graph.context import build_execution_context, build_routing_context

    merged_state = {**state, **result}
    result["routing_context"] = build_routing_context(merged_state).model_dump()
    result["execution_context"] = build_execution_context(merged_state).model_dump()
    logger.info(
        "retrieve_schema 状态写回完成",
        datasource=datasource_name,
        table_count=len(result["relevant_tables"]),
        enum_columns=len(enum_dictionary),
        knowledge_chars=len(knowledge_text),
        memory_chars=len(memory_text),
        merged_context_chars=len(merged_context),
        knowledge_source_count=len(knowledge_sources),
        knowledge_categories=sorted({str(item.get("category", "")) for item in knowledge_sources}),
        business_rule_count=len(raw_business_rules),
        few_shot_count=len(few_shot_examples[:5]),
    )
    return result


# 方法作用：从知识向量存储加载数据源字段枚举，并在增强数据故障时降级为空字典。
# Args: datasource - 数据源名称；tables - 当前相关表列表。
# Returns: 表字段到枚举值列表的映射，检索故障时返回空字典。
async def _load_enum_dictionary(datasource: str, tables: list) -> dict[str, list[str]]:
    """从知识库加载每列的合法枚举值列表。

    用户上传的知识库文档中可定义: status: paid|refunded|cancelled
    """
    logger.debug("枚举值字典加载入口", datasource=datasource, table_count=len(tables))
    try:
        from src.knowledge.retrieval import build_knowledge_filters
        from src.memory.vector_store import get_vector_store
        store = await get_vector_store()
        enum_dict: dict[str, list[str]] = {}
        for category in ("column", "enum_value"):
            results = await store.get_by_filter(
                build_knowledge_filters(datasource=datasource, category=category),
                limit=200,
            )
            for result in results:
                metadata = dict(result.metadata or {})
                column = str(metadata.get("column_name", "") or "")
                table = str(metadata.get("table_name", "") or "")
                values = metadata.get("enum_values") or metadata.get("values", "")
                if isinstance(values, str):
                    values = [value.strip() for value in values.split("|") if value.strip()]
                if column and values:
                    enum_dict[f"{table}.{column}" if table else column] = [str(value) for value in values]
        logger.info("枚举值字典加载完成", datasource=datasource, columns=len(enum_dict))
        return enum_dict
    except Exception as exc:
        logger.error(
            "枚举值字典加载失败，降级为空字典",
            datasource=datasource,
            error=str(exc),
            exc_info=True,
        )
        return {}


async def _load_knowledge_context(datasource: str, query: str) -> str:
    """语义检索知识库 — 用用户查询做向量匹配，返回 Top-3 完整 chunk。

    与 LLM prompt 拼接：
    - 每个 chunk 完整注入（≤1000 字符），不做 80 字符截断
    - 只返回最相关的 Top-3，避免上下文爆炸
    """
    try:
        from src.knowledge.content_safety import render_trusted_knowledge_context
        from src.knowledge.retrieval import search_knowledge
        from src.memory.vector_store import get_vector_store
        store = await get_vector_store()
        total = await store.count()
        if total == 0:
            return ""

        search_query = query if query else datasource
        search_tasks = [
            search_knowledge(store, search_query, datasource=datasource, top_k=8),
            # 用户上传、人工文档和用户修正分别召回，避免大量自动 Schema 条目占满候选窗口。
            *[
                search_knowledge(
                    store,
                    search_query,
                    datasource=datasource,
                    source=source,
                    top_k=5,
                )
                for source in ("user_upload", "manual_doc", "user_correction")
            ],
        ]
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)
        unique: dict[str, Any] = {}
        for candidate_group in search_results:
            if isinstance(candidate_group, Exception):
                logger.warning("知识优先来源召回失败", error=str(candidate_group))
                continue
            for evidence in candidate_group:
                unique[evidence.source_id] = evidence
        relevant = sorted(
            unique.values(),
            key=lambda evidence: (
                float(evidence.scores.get("rerank", evidence.scores.get("fused", 0.0)) or 0.0),
                float(evidence.scores.get("knowledge_priority", 0.0) or 0.0),
            ),
            reverse=True,
        )

        top_chunks: list[str] = []
        source_summaries: list[dict] = []
        for evidence in relevant[:3]:
            chunk = render_trusted_knowledge_context(evidence, max_chars=1000)
            top_chunks.append(chunk)
            source_summaries.append(_knowledge_source_summary(evidence))
            logger.debug(
                "知识库匹配",
                score=evidence.scores.get("relevance", 0.0),
                source_id=evidence.source_id[:30],
                category=str(evidence.metadata.get("category", "") or ""),
                source=str(evidence.metadata.get("source", "") or ""),
                lexical_score=evidence.scores.get("lexical", 0.0),
                knowledge_priority=evidence.scores.get("knowledge_priority", 0.0),
            )

        display_sources = _deduplicate_knowledge_sources(source_summaries)
        if top_chunks:
            logger.info("知识库语义检索命中", datasource=datasource or "全部",
                        total=total, matched=len(relevant), top=len(top_chunks),
                        query=query[:60] if query else "",
                        source_count=len(display_sources))
            return KnowledgeContext("\n\n---\n\n".join(top_chunks), display_sources)
        logger.info("知识库无匹配结果", datasource=datasource or "全部",
                    total=total, query=query[:60] if query else "")
        return ""
    except Exception as e:
        logger.error("知识库检索失败", error=str(e), exc_info=True)
        return ""


# 方法作用：动态 Few-shot 检索——从长期记忆与混合检索候选中选择历史 SQL 示例（spec/62 任务 7）。
# Args: state - 当前图状态；contexts - 请求上下文；datasource - 数据源；dialect - 方言；tables - 授权表；tenant_id - 租户。
# Returns: generate_sql grounding 兼容的示例字典列表（已脱敏、已过滤、0~max 条）。
async def _load_dynamic_few_shot(
    state: AnalysisState,
    contexts: Any,
    datasource: str,
    dialect: str,
    tables: list,
    tenant_id: int,
) -> list[dict]:
    try:
        from src.config import get_settings
        from src.knowledge.few_shot_retriever import FewShotRetriever, examples_to_state
        from src.knowledge.retrieval_contracts import FewShotConfig
        from src.memory.long_term_store import get_long_term_memory_store

        settings = get_settings()
        config = FewShotConfig(
            max_examples=int(getattr(settings, "retrieval_few_shot_max", 3)),
            min_confidence=float(getattr(settings, "retrieval_few_shot_min_confidence", 0.6)),
        )
        memory_store = await get_long_term_memory_store()
        retriever = FewShotRetriever(config, memory_store)
        identity = {
            "tenant_id": tenant_id,
            "user_id": getattr(contexts.request, "user_id", 0) or 0,
            "role": getattr(contexts.request, "user_role", "") or "",
        }
        schema_tables = {str(t.name).lower() for t in tables}
        examples = await retriever.retrieve(
            contexts.request.user_query,
            dialect=dialect,
            datasource=datasource,
            identity=identity,
            schema_tables=schema_tables,
        )
        state_examples = examples_to_state(examples)
        logger.info(
            "动态 Few-shot 检索完成",
            selected=len(state_examples),
            sources=[example.source for example in examples],
        )
        return state_examples
    except Exception as exc:
        logger.warning(
            "动态 Few-shot 检索失败，回退快照模板",
            error=type(exc).__name__,
            reason=str(exc)[:120],
        )
        return list(getattr(state.get("resolved_schema"), "sql_templates", []) or []) if state.get("resolved_schema") else []


# 方法作用：生成前端可展示的知识来源摘要，避免把完整知识正文写回结果卡片。
# Args: evidence - 已命中的知识证据。
# Returns: 来源文件、类别、定位和相关性组成的结构化摘要。
def _knowledge_source_summary(evidence: Any) -> dict[str, Any]:
    metadata = evidence.metadata or {}
    return {
        "source_id": str(evidence.source_id),
        "category": str(metadata.get("category", "") or "general"),
        "source": str(metadata.get("source", "") or "unknown"),
        "source_file": str(metadata.get("source_file", "") or ""),
        "table_name": str(metadata.get("table_name", "") or ""),
        "locator": dict(evidence.locator or {}),
        "relevance": round(float(evidence.scores.get("rerank", evidence.scores.get("fused", 0.0)) or 0.0), 4),
        "trust_level": "trusted_knowledge",
        "match_count": 1,
    }


# 方法作用：按知识文件或结构化来源聚合前端摘要，正文检索结果保持不变。
# Args: sources - 按相关性排序的知识来源摘要。
# Returns: 保持首次出现顺序并附带命中分块数的唯一来源列表。
def _deduplicate_knowledge_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], dict[str, Any]] = {}
    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            continue
        normalized = dict(source)
        source_type = str(normalized.get("source", "") or "")
        source_file = str(normalized.get("source_file", "") or "")
        table_name = str(normalized.get("table_name", "") or "")
        category = str(normalized.get("category", "") or "")
        source_id = str(normalized.get("source_id", "") or "")
        if source_file:
            key = ("file", source_type, source_file)
        elif table_name:
            key = ("table", source_type, table_name, category)
        else:
            key = ("id", source_id or str(index))
        existing = grouped.get(key)
        if existing is None:
            normalized["match_count"] = max(1, int(normalized.get("match_count", 1) or 1))
            grouped[key] = normalized
            continue
        existing["match_count"] = int(existing.get("match_count", 1) or 1) + max(
            1,
            int(normalized.get("match_count", 1) or 1),
        )
        existing["relevance"] = max(
            float(existing.get("relevance", 0.0) or 0.0),
            float(normalized.get("relevance", 0.0) or 0.0),
        )
    return list(grouped.values())
