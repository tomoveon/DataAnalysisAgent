"""知识库检索边界：统一租户、可见性、数据源过滤和证据转换。"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from src.api.auth import get_current_tenant_id, get_current_user_id
from src.app_context import get_tenant_policy
from src.knowledge.asset_models import Evidence
from src.logging_config import get_logger

logger = get_logger(__name__)


# 构造所有知识检索必须携带的结构化过滤条件。
# Args: datasource - 可选数据库数据源名称；category - 可选知识类别；asset_id - 可选资产 ID。
#       owner_only - 是否限制当前用户；tenant_id - 测试或后台任务显式租户；source - 可选知识来源。
# Returns: VectorStore 兼容的 metadata 精确过滤字典。
def build_knowledge_filters(
    datasource: str = "",
    category: str = "",
    asset_id: str = "",
    owner_only: bool = False,
    tenant_id: int | None = None,
    source: str = "",
) -> dict[str, Any]:
    logger.debug(
        "构造知识检索过滤入口",
        datasource=datasource,
        category=category,
        asset_id=asset_id,
        source=source,
        owner_only=owner_only,
    )
    from src.api.auth import get_current_role

    platform = get_current_role() == "super_admin"
    filters: dict[str, Any] = {"visibility": "system" if platform else "tenant"}
    policy = get_tenant_policy()
    effective_tenant_id = tenant_id if tenant_id is not None else get_current_tenant_id()
    if not platform and policy.tenant_filter(effective_tenant_id, explicit=tenant_id is not None):
        filters["tenant_id"] = effective_tenant_id
        if owner_only:
            filters["owner_user_id"] = get_current_user_id()
    if datasource:
        filters["datasource"] = datasource
    if category:
        filters["category"] = category
    if asset_id:
        filters["asset_id"] = asset_id
    if source:
        filters["source"] = source
    # 每次检索都触发，属于循环内进度，按项目规则只能用 debug
    logger.debug("构造知识检索过滤完成", filter_keys=sorted(filters))
    return filters


# 构造当前身份可访问的系统、租户和个人三组知识过滤条件。
# Args: datasource - 可选数据库数据源名称；category - 可选知识类别；asset_id - 可选资产 ID；
#       tenant_id - 后台任务显式租户；user_id - 后台任务显式用户；source - 可选知识来源；
#       unbound_only - 仅关键字，True 时下推精确空 datasource，与非空 datasource 互斥。
# Returns: 三组彼此隔离的 VectorStore metadata 精确过滤字典。
def build_accessible_knowledge_filters(
    datasource: str = "",
    category: str = "",
    asset_id: str = "",
    tenant_id: int | None = None,
    user_id: int | None = None,
    source: str = "",
    *,
    unbound_only: bool = False,
) -> list[dict[str, Any]]:
    logger.debug(
        "构造可访问知识过滤入口",
        datasource=datasource,
        category=category,
        asset_id=asset_id,
        source=source,
        tenant_id=tenant_id,
        user_id=user_id,
        unbound_only=unbound_only,
    )
    if unbound_only and datasource:
        raise ValueError("unbound_only 不能与非空 datasource 同时使用")
    policy = get_tenant_policy()
    current_tenant_id = tenant_id if tenant_id is not None else get_current_tenant_id()
    current_user_id = user_id if user_id is not None else get_current_user_id()
    shared: dict[str, Any] = {}
    if datasource:
        shared["datasource"] = datasource
    elif unbound_only:
        # 精确匹配空 datasource：缺少该 metadata 的历史条目自然落选（失败关闭）。
        shared["datasource"] = ""
    if category:
        shared["category"] = category
    if asset_id:
        shared["asset_id"] = asset_id
    if source:
        shared["source"] = source

    filters: list[dict[str, Any]] = [{"visibility": "system", **shared}]
    from src.api.auth import get_current_role

    if get_current_role() == "super_admin":
        return filters
    tenant_filter: dict[str, Any] = {"visibility": "tenant", **shared}
    private_filter: dict[str, Any] = {"visibility": "private", **shared}
    if policy.tenant_filter(current_tenant_id, explicit=tenant_id is not None):
        tenant_filter["tenant_id"] = current_tenant_id
        private_filter["tenant_id"] = current_tenant_id
    private_filter["owner_user_id"] = current_user_id
    filters.extend([tenant_filter, private_filter])
    # 每次检索都触发，属于循环内进度，按项目规则只能用 debug
    logger.debug(
        "构造可访问知识过滤完成",
        scope_count=len(filters),
        tenant_id=current_tenant_id,
        user_id=current_user_id,
    )
    return filters


# 方法作用：构造知识库管理页的可见范围过滤，超管与显式勾选时包含 system。
# Args: category - 可选分类下推条件；include_system - 非超管是否放宽只读查看系统知识。
# Returns: 管理页可用的 metadata 过滤条件组列表。
def build_admin_visible_filters(
    category: str = "",
    *,
    include_system: bool = False,
) -> list[dict[str, Any]]:
    """管理页可见范围：system（条件性）+ 本租户 tenant + 本人 private。"""
    logger.debug("构造管理页可见过滤入口", category=category, include_system=include_system)
    from src.api.auth import (
        get_current_tenant_id,
        get_current_user_id,
        is_platform_super_admin,
    )

    policy = get_tenant_policy()
    current_tenant_id = get_current_tenant_id()
    current_user_id = get_current_user_id()
    shared: dict[str, Any] = {}
    if category:
        shared["category"] = category

    filters: list[dict[str, Any]] = []
    # 超管默认即含 system；非超管仅在显式勾选时放宽为只读可见。
    if is_platform_super_admin() or include_system:
        filters.append({"visibility": "system", **shared})

    tenant_filter: dict[str, Any] = {"visibility": "tenant", **shared}
    private_filter: dict[str, Any] = {"visibility": "private", **shared}
    if policy.tenant_filter(current_tenant_id, explicit=False):
        tenant_filter["tenant_id"] = current_tenant_id
        private_filter["tenant_id"] = current_tenant_id
    private_filter["owner_user_id"] = current_user_id
    filters.extend([tenant_filter, private_filter])
    logger.debug(
        "构造管理页可见过滤完成",
        scope_count=len(filters),
        tenant_id=current_tenant_id,
        user_id=current_user_id,
    )
    return filters


# 将 VectorStore 搜索结果转换成带来源定位的 Evidence。
# Args: result - VectorSearchResult；default_version - 缺少元数据时的版本回退值。
# Returns: 可供分析产物和 API 返回的 Evidence。
def vector_result_to_evidence(result: Any, default_version: str = "v1") -> Evidence:
    logger.debug("转换知识检索证据入口", result_id=getattr(result, "id", ""))
    metadata = dict(getattr(result, "metadata", {}) or {})
    locator = metadata.get("locator", metadata.get("locator_json", {}))
    if isinstance(locator, str):
        try:
            locator = json.loads(locator)
        except (TypeError, json.JSONDecodeError):
            locator = {"raw": locator}
    if not isinstance(locator, dict) or not locator:
        locator = {"source_file": metadata.get("source_file", "")}
    evidence = Evidence(
        content=str(getattr(result, "content", "") or ""),
        source_id=str(getattr(result, "id", "") or ""),
        version=str(metadata.get("document_version", default_version) or default_version),
        locator=locator,
        scores={"relevance": float(getattr(result, "score", 0.0) or 0.0)},
        metadata=metadata,
    )
    logger.debug(
        "转换知识检索证据完成",
        source_id=evidence.source_id,
        version=evidence.version,
    )
    return evidence


class KnowledgeBackendUnavailable(RuntimeError):
    """知识库后端整体不可用，区别于「确实没有命中」。"""


# 执行带强制范围过滤的语义检索并去重排序。
# Args: store - VectorStore 实例；query - 用户检索文本；datasource - 数据源名称。
#       category - 可选知识类别；asset_id - 可选资产 ID；top_k - 返回数量；source - 可选知识来源；
#       unbound_only - 仅关键字，True 时只检索明确未绑定数据源的知识；
#       fail_on_backend_error - 仅关键字，True 时所有范围分组都失败则抛 KnowledgeBackendUnavailable。
# Returns: 按相关性排序的 Evidence 列表。
# Raises: KnowledgeBackendUnavailable - 开启严格模式且后端整体不可用。
async def search_knowledge(
    store: Any,
    query: str,
    datasource: str = "",
    category: str = "",
    asset_id: str = "",
    top_k: int = 5,
    hybrid: bool = True,
    source: str = "",
    *,
    unbound_only: bool = False,
    fail_on_backend_error: bool = False,
) -> list[Evidence]:
    logger.debug(
        "安全知识检索入口",
        query_chars=len(query),
        datasource=datasource,
        category=category,
        source=source,
        top_k=top_k,
        unbound_only=unbound_only,
    )
    if not query.strip():
        logger.info("安全知识检索跳过", reason="查询为空")
        return []
    # 结构化混合检索模式（spec/62）：非 baseline 走多通道编排器，baseline 保持原有实现不变。
    retrieval_mode = _resolve_retrieval_mode()
    if retrieval_mode != "baseline":
        return await _hybrid_search_knowledge(
            store,
            query,
            datasource=datasource,
            category=category,
            asset_id=asset_id,
            top_k=top_k,
            source=source,
            unbound_only=unbound_only,
            fail_on_backend_error=fail_on_backend_error,
            mode=retrieval_mode,
        )
    filter_groups = build_accessible_knowledge_filters(
        datasource=datasource,
        category=category,
        asset_id=asset_id,
        source=source,
        unbound_only=unbound_only,
    )
    bounded_top_k = min(max(top_k, 1), 50)
    # 请求级查询向量复用（spec/62）：三范围循环共用一次编码；检索算法与结果不变，
    # 后端不支持 query_vector 时回退文本编码（与 hybrid 路径同款兼容回退）。
    query_vector: list[float] | None = None
    dense_embedder = _build_dense_embedder(store)
    if dense_embedder is not None:
        query_vector = await dense_embedder(query)
    unique: dict[str, Evidence] = {}
    scope_priority = {"system": 1, "private": 2, "tenant": 3}
    backend_failures = 0
    backend_successes = 0
    for filters in filter_groups:
        try:
            if query_vector is None:
                # 无嵌入能力时调用形态与升级前完全一致（不多传 kwarg）。
                results = await store.search(query, top_k=bounded_top_k, filters=filters)
            else:
                results = await store.search(
                    query, top_k=bounded_top_k, filters=filters, query_vector=query_vector
                )
        except Exception as exc:
            from src.failure_policy import FailureDomain, fallback_allowed

            backend_failures += 1
            if not fallback_allowed(FailureDomain.KNOWLEDGE):
                raise
            logger.error(
                "知识库向量分范围召回失败",
                visibility=filters.get("visibility", ""),
                error=str(exc),
                exc_info=True,
            )
            continue
        backend_successes += 1
        for result in results:
            evidence = vector_result_to_evidence(result)
            if not evidence.source_id:
                continue
            visibility = str(filters.get("visibility", "tenant"))
            evidence.metadata.setdefault("visibility", visibility)
            logger.debug(
                "知识向量候选边界",
                source_id=evidence.source_id[:40],
                category=str(evidence.metadata.get("category", "") or ""),
                source=str(evidence.metadata.get("source", "") or ""),
                visibility=visibility,
                relevance=evidence.scores.get("relevance", 0.0),
            )
            evidence.scores["vector"] = evidence.scores.get("relevance", 0.0)
            evidence.scores["lexical"] = 0.0
            evidence.scores["scope_priority"] = float(scope_priority.get(visibility, 0))
            evidence.scores["knowledge_priority"] = _knowledge_priority(evidence)
            evidence.scores["fused"] = _fused_score(evidence)
            existing = unique.get(evidence.source_id)
            if (
                existing is None
                or evidence.scores["scope_priority"] > existing.scores.get("scope_priority", 0.0)
                or evidence.scores["fused"] > existing.scores.get("fused", 0.0)
            ):
                unique[evidence.source_id] = evidence

        if hybrid and hasattr(store, "get_by_filter"):
            try:
                lexical_entries = await store.get_by_filter(
                    filters,
                    limit=min(max(bounded_top_k * 20, 60), 1000),
                )
                for entry in lexical_entries:
                    lexical_score = _lexical_score(query, entry.content, entry.metadata)
                    if lexical_score <= 0:
                        continue
                    evidence = vector_result_to_evidence(
                        type("LexicalResult", (), {
                            "id": entry.id,
                            "content": entry.content,
                            "metadata": entry.metadata,
                            "score": lexical_score,
                        })(),
                    )
                    visibility = str(filters.get("visibility", "tenant"))
                    evidence.metadata.setdefault("visibility", visibility)
                    logger.debug(
                        "知识关键词候选边界",
                        source_id=evidence.source_id[:40],
                        category=str(evidence.metadata.get("category", "") or ""),
                        source=str(evidence.metadata.get("source", "") or ""),
                        visibility=visibility,
                        lexical=lexical_score,
                    )
                    priority = float(scope_priority.get(visibility, 0))
                    existing = unique.get(evidence.source_id)
                    if existing:
                        existing_priority = existing.scores.get("scope_priority", 0.0)
                        if priority >= existing_priority:
                            existing.scores["lexical"] = max(
                                lexical_score,
                                existing.scores.get("lexical", 0.0),
                            )
                            existing.scores["scope_priority"] = priority
                            existing.scores["knowledge_priority"] = _knowledge_priority(existing)
                            existing.scores["fused"] = _fused_score(existing)
                    else:
                        evidence.scores["vector"] = 0.0
                        evidence.scores["lexical"] = lexical_score
                        evidence.scores["scope_priority"] = priority
                        evidence.scores["knowledge_priority"] = _knowledge_priority(evidence)
                        evidence.scores["fused"] = _fused_score(evidence)
                        unique[evidence.source_id] = evidence
            except Exception as exc:
                from src.failure_policy import FailureDomain, fallback_allowed

                if not fallback_allowed(FailureDomain.KNOWLEDGE):
                    raise
                logger.error(
                    "知识库关键词分范围召回失败，保留向量结果",
                    visibility=filters.get("visibility", ""),
                    error=str(exc),
                    exc_info=True,
                )
    if fail_on_backend_error and backend_failures and not backend_successes:
        # 所有范围分组都失败：这是后端不可用，不能伪装成「知识库没有该口径」。
        raise KnowledgeBackendUnavailable("知识库检索后端不可用")
    from src.knowledge.reranker import rerank_evidence
    candidates = sorted(
        unique.values(),
        key=lambda item: item.scores.get("fused", item.scores.get("relevance", 0.0)),
        reverse=True,
    )
    logger.debug("知识证据重排切换线程池", candidates=len(candidates), top_k=bounded_top_k)
    ordered = await asyncio.to_thread(rerank_evidence, candidates, query, bounded_top_k)
    # 每次检索都触发，属于循环内进度，按项目规则只能用 debug
    logger.debug(
        "安全知识检索完成",
        hits=len(ordered),
        scope_count=len(filter_groups),
        hybrid=hybrid,
        category_counts=_count_metadata(ordered, "category"),
        source_counts=_count_metadata(ordered, "source"),
        top_sources=[item.source_id[:40] for item in ordered[:5]],
    )
    return ordered


# 方法作用：按知识类别和来源计算业务知识优先级，避免 Schema 自动枚举淹没业务规则。
# Args: evidence - 已转换的知识证据。
# Returns: 0 到 1 之间的可信业务优先级分数。
def _knowledge_priority(evidence: Evidence) -> float:
    metadata = evidence.metadata or {}
    category = str(metadata.get("category", "") or "").strip().lower()
    source = str(metadata.get("source", "") or "").strip().lower()
    category_scores = {
        "business_rule": 1.0,
        "metric": 0.98,
        "indicator": 0.98,
        "sql_template": 0.86,
        "general": 0.78,
        "table": 0.28,
        "column": 0.14,
        "enum_value": 0.12,
    }
    source_scores = {
        "manual_doc": 1.0,
        "user_upload": 0.96,
        "user_correction": 0.95,
        "orm_model": 0.72,
        "db_comment": 0.66,
        "auto_introspect": 0.18,
        "system_warning": 0.0,
    }
    category_score = category_scores.get(category, 0.55)
    source_score = source_scores.get(source, 0.5)
    return round(category_score * 0.65 + source_score * 0.35, 4)


# 方法作用：把向量、关键词、范围和业务优先级合并为可比较的召回分数。
# Args: evidence - 已写入基础分数的证据。
# Returns: 用于候选排序的融合分数。
def _fused_score(evidence: Evidence) -> float:
    vector = float(evidence.scores.get("vector", evidence.scores.get("relevance", 0.0)) or 0.0)
    lexical = float(evidence.scores.get("lexical", 0.0) or 0.0)
    scope = float(evidence.scores.get("scope_priority", 0.0) or 0.0)
    business_priority = float(evidence.scores.get("knowledge_priority", _knowledge_priority(evidence)) or 0.0)
    return vector * 0.65 + lexical * 0.75 + scope * 0.03 + business_priority * 0.4


# 方法作用：统计结果中来源或类别的数量，供检索诊断日志使用。
# Args: evidence - 检索结果；field_name - metadata 字段名。
# Returns: 字段值到数量的映射。
def _count_metadata(evidence: list[Evidence], field_name: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in evidence:
        value = str(item.metadata.get(field_name, "") or "unknown")
        counts[value] = counts.get(value, 0) + 1
    return counts


# 方法作用：计算查询与知识正文/字段元数据的关键词重叠分数。
# Args: query - 用户查询；content - 知识正文；metadata - 表名、字段名和标签等元数据。
# Returns: 0 到 1 之间的词法相关性分数。
def _lexical_score(query: str, content: str, metadata: dict[str, Any] | None = None) -> float:
    logger.debug("计算知识词法相关性入口", query_chars=len(query))
    query_tokens = set(_tokenize(query))
    if not query_tokens:
        return 0.0
    body_tokens = set(_tokenize(content))
    meta = metadata or {}
    field_text = " ".join(str(meta.get(key, "")) for key in ("table_name", "column_name", "tags", "asset_id"))
    field_tokens = set(_tokenize(field_text))
    body_overlap = len(query_tokens & body_tokens) / len(query_tokens)
    field_overlap = len(query_tokens & field_tokens) / len(query_tokens)
    result = min(1.0, body_overlap * 0.6 + field_overlap * 0.4)
    logger.debug("计算知识词法相关性完成", score=round(result, 4))
    return result


# 方法作用：切分中英文字段名和查询词，支持专有名词精确匹配。
# Args: text - 待分词文本。
# Returns: 规范化 token 列表。
def _tokenize(text: str) -> list[str]:
    logger.debug("知识查询分词入口", text_size=len(text))
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", str(text).lower())
    logger.debug("知识查询分词完成", token_count=len(tokens))
    return tokens


# ──────────────────── 结构化混合检索接入（spec/62 §4） ────────────────────

# 持久化的混合检索运行时（BM25 索引缓存跨请求复用），配置变更时重建。
_HYBRID_RUNTIME: dict[str, Any] = {"signature": None, "retriever": None}


# 方法作用：读取当前混合检索逻辑模式（默认 baseline 保持兼容）。
# Args: 无。
# Returns: RetrievalMode 字符串；配置异常时回退 baseline。
def _resolve_retrieval_mode() -> str:
    try:
        from src.config import get_settings

        mode = str(getattr(get_settings(), "retrieval_mode", "baseline") or "baseline")
    except Exception as exc:
        logger.warning("读取检索模式配置失败，回退 baseline", error=type(exc).__name__)
        return "baseline"
    if mode not in ("baseline", "hybrid_rrf", "hybrid_rrf_graph", "hybrid_rrf_graph_rerank", "full"):
        logger.warning("非法检索模式配置，回退 baseline", mode=str(mode))
        return "baseline"
    return mode


# 方法作用：按当前配置构建或复用持久化 HybridRetriever（配置签名变化时重建，BM25 索引缓存随之失效）。
# Args: settings - 当前应用配置。
# Returns: (HybridRetriever, RetrievalConfig)。
def _get_hybrid_runtime(settings: Any) -> tuple[Any, Any]:
    from src.knowledge.hybrid_retriever import HybridRetriever
    from src.knowledge.retrieval_contracts import (
        Bm25Config,
        ContextBudgetConfig,
        ExactMatchConfig,
        FewShotConfig,
        GraphConfig,
        RetrievalConfig,
        RerankerConfig,
        RrfFusionConfig,
    )

    config = RetrievalConfig(
        mode=str(getattr(settings, "retrieval_mode", "baseline")),
        dense_top_k=int(getattr(settings, "retrieval_dense_top_k", 20)),
        rrf=RrfFusionConfig(k=int(getattr(settings, "retrieval_rrf_k", 60))),
        bm25=Bm25Config(
            k1=float(getattr(settings, "retrieval_bm25_k1", 1.5)),
            b=float(getattr(settings, "retrieval_bm25_b", 0.75)),
            top_k=int(getattr(settings, "retrieval_bm25_top_k", 20)),
            max_docs=int(getattr(settings, "retrieval_bm25_max_docs", 20000)),
        ),
        exact=ExactMatchConfig(top_k=int(getattr(settings, "retrieval_exact_top_k", 15))),
        graph=GraphConfig(
            max_hops=int(getattr(settings, "retrieval_graph_max_hops", 3)),
            max_expanded_tables=int(getattr(settings, "retrieval_graph_max_expanded_tables", 8)),
        ),
        reranker=RerankerConfig(
            type=str(getattr(settings, "retrieval_reranker_type", "lightweight")),
            model_path=str(getattr(settings, "retrieval_reranker_model_path", "") or ""),
            top_n=int(getattr(settings, "retrieval_reranker_top_n", 20)),
        ),
        few_shot=FewShotConfig(
            max_examples=int(getattr(settings, "retrieval_few_shot_max", 3)),
            min_confidence=float(getattr(settings, "retrieval_few_shot_min_confidence", 0.6)),
        ),
        context_budget=ContextBudgetConfig(),
    )
    signature = config.model_dump_json()
    if _HYBRID_RUNTIME["signature"] != signature or _HYBRID_RUNTIME["retriever"] is None:
        _HYBRID_RUNTIME["signature"] = signature
        _HYBRID_RUNTIME["retriever"] = HybridRetriever(config)
        logger.info("混合检索运行时已重建", mode=config.mode)
    return _HYBRID_RUNTIME["retriever"], config


# 方法作用：构造请求级查询向量编码器（embedding_cache 缺失或禁用时返回 None）。
# Args: store - VectorStore 实例。
# Returns: 异步编码函数或 None。
def _build_dense_embedder(store: Any) -> Any:
    try:
        from src.config import get_settings

        enabled = bool(getattr(get_settings(), "retrieval_embedding_reuse_enabled", True))
    except Exception as exc:
        # 降级路径必须留痕：配置读取失败时按默认开启处理（与默认值一致）。
        logger.debug("Embedding 复用开关读取失败，按默认开启", error=type(exc).__name__)
        enabled = True
    if not enabled:
        return None

    async def embed(text: str) -> list[float] | None:
        try:
            from src.memory.embedding_cache import embed_query_cached

            return await embed_query_cached(store, text)
        except ImportError:
            return None
        except Exception as exc:
            logger.warning("请求级向量编码失败，回退后端文本编码", error=type(exc).__name__)
            return None

    return embed


# 方法作用：结构化混合检索入口——多通道召回 + RRF 融合 +（图/重排），输出 Evidence 兼容结果。
# Args: store - VectorStore；query - 用户查询；其余与 search_knowledge 同义；mode - 逻辑模式。
# Returns: Evidence 列表。
# Raises: KnowledgeBackendUnavailable - 全通道故障且策略不允许降级或开启严格模式。
async def _hybrid_search_knowledge(
    store: Any,
    query: str,
    *,
    datasource: str = "",
    category: str = "",
    asset_id: str = "",
    top_k: int = 5,
    source: str = "",
    unbound_only: bool = False,
    fail_on_backend_error: bool = False,
    mode: str = "hybrid_rrf",
) -> list[Evidence]:
    from src.config import get_settings
    from src.knowledge.hybrid_retriever import (
        HybridCorpus,
        HybridRetrievalUnavailable,
        knowledge_corpus_provider,
    )
    from src.knowledge.retrieval_contracts import RetrievalQuery

    settings = get_settings()
    retriever, config = _get_hybrid_runtime(settings)
    filter_groups = build_accessible_knowledge_filters(
        datasource=datasource,
        category=category,
        asset_id=asset_id,
        source=source,
        unbound_only=unbound_only,
    )
    retrieval_query = RetrievalQuery(
        query=query,
        datasource=datasource,
        category=category,
        asset_id=asset_id,
        source=source,
        top_k=min(max(top_k, 1), 50),
        mode=mode,  # type: ignore[arg-type]
        filter_groups=filter_groups,
    )

    async def dense_search(
        filters: dict[str, Any], dense_top_k: int, query_vector: list[float] | None
    ) -> list[Any]:
        try:
            return await store.search(
                query, top_k=min(max(dense_top_k, 1), 50), filters=filters, query_vector=query_vector
            )
        except TypeError:
            # 旧版后端不支持 query_vector：回退文本编码路径。
            return await store.search(query, top_k=min(max(dense_top_k, 1), 50), filters=filters)

    corpus = HybridCorpus(
        corpus_provider=knowledge_corpus_provider(
            store, max_docs=int(getattr(config.bm25, "max_docs", 20000))
        ),
        dense_search=dense_search,
        dense_embedder=_build_dense_embedder(store),
    )
    try:
        result = await retriever.retrieve(retrieval_query, corpus)
    except HybridRetrievalUnavailable as exc:
        from src.failure_policy import FailureDomain, fallback_allowed

        logger.error(
            "混合检索全通道故障",
            error_segments=len([part for part in str(exc).split(",") if part.strip()]),
            exc_info=True,
        )
        if fail_on_backend_error or not fallback_allowed(FailureDomain.KNOWLEDGE):
            raise KnowledgeBackendUnavailable("混合检索后端不可用") from exc
        return []
    evidence_list = [_candidate_to_evidence(candidate) for candidate in result.candidates]
    logger.debug(
        "混合知识检索完成",
        mode=mode,
        hits=len(evidence_list),
        channel_counts=result.trace.channel_counts,
        graph_expanded=len(result.trace.graph_expanded_tables),
        rerank_method=result.trace.rerank_method,
    )
    return evidence_list


# 方法作用：把统一候选转换为 Evidence（保留 scores 键兼容下游 rerank/fused 排序消费方）。
# Args: candidate - 混合检索候选。
# Returns: Evidence 对象。
def _candidate_to_evidence(candidate: Any) -> Evidence:
    metadata = dict(candidate.metadata or {})
    metadata.setdefault("visibility", str(candidate.visibility or ""))
    metadata["channel_ranks"] = dict(candidate.channel_ranks)
    metadata["channel_scores"] = dict(candidate.channel_scores)
    metadata["match_reasons"] = list(candidate.match_reasons)
    if candidate.join_paths:
        metadata["join_paths"] = [path.model_dump() for path in candidate.join_paths]
    final_score = float(
        candidate.final_score or candidate.rerank_score or candidate.rrf_score or 0.0
    )
    content = str(candidate.content or "").strip() or str(candidate.title or "").strip() or str(
        candidate.resource_id
    )
    locator = dict(candidate.locator or {})
    if not locator:
        locator = {"source": "hybrid_retrieval", "resource_type": str(candidate.resource_type)}
    evidence = Evidence(
        content=content,
        source_id=str(candidate.resource_id),
        version=str(candidate.version or "v1"),
        locator=locator,
        scores={
            "relevance": final_score,
            "rerank": final_score,
            "fused": final_score,
            "vector": float(candidate.channel_scores.get("dense", 0.0) or 0.0),
            "lexical": float(candidate.channel_scores.get("bm25", 0.0) or 0.0),
            "exact": float(candidate.channel_scores.get("exact", 0.0) or 0.0),
        },
        metadata=metadata,
    )
    return evidence
