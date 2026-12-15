"""结构化混合检索编排器（spec/62 §2/§4，任务 4/5/6 主链）。

多通道并行召回（Dense / BM25 / Exact Match）→ RRF 融合去重 →
Schema Graph 多跳补全 → Reranker 重排 → 分类型上下文候选输出。
所有通道逐授权过滤组下推；通道失败按故障策略降级（区分无结果与后端故障）。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.knowledge.bm25_retriever import Bm25Retriever, IndexedDocument, IndexedField
from src.knowledge.exact_retriever import ExactRetriever
from src.knowledge.rank_fusion import apply_type_quota, rrf_fuse
from src.knowledge.retrieval_contracts import (
    RetrievalCandidate,
    RetrievalConfig,
    RetrievalMode,
    RetrievalQuery,
    RetrievalResult,
    RetrievalTrace,
)
from src.logging_config import get_logger

logger = get_logger(__name__)

# 知识语料单组拉取上限：BM25/Exact 语料来自授权过滤组的全量条目（非其他通道的截断集）。
_CORPUS_FETCH_LIMIT = 2000

# metadata.category → 候选资源类型映射。
_CATEGORY_TYPE_MAP: dict[str, str] = {
    "table": "table",
    "column": "column",
    "metric": "metric",
    "indicator": "metric",
    "enum_value": "enum",
    "sql_template": "few_shot",
}

# BM25/Exact 语料字段权重：表名 3.0、列名 2.5、标签 1.5、注释/正文 1.2/1.0。
_FIELD_WEIGHTS = {
    "table_name": 3.0,
    "column_name": 2.5,
    "tags": 1.5,
    "comment": 1.2,
    "content": 1.0,
}


class HybridRetrievalUnavailable(RuntimeError):
    """所有检索通道均失败：这是后端不可用，不能伪装成无命中。"""


# 方法作用：按 metadata.category 映射候选资源类型。
# Args: metadata - 候选元数据。
# Returns: 资源类型字符串（未识别归入 knowledge）。
def candidate_type_from_metadata(metadata: dict[str, Any]) -> str:
    category = str(metadata.get("category", "") or "").strip().lower()
    return _CATEGORY_TYPE_MAP.get(category, "knowledge")


@dataclass
class HybridCorpus:
    """混合检索的外部依赖集合：语料供给、Dense 通道与可选 Schema 图。"""

    # 每个授权过滤组的语料供给（IndexedDocument 列表），BM25/Exact 共用。
    corpus_provider: Callable[[dict[str, Any]], Awaitable[Sequence[IndexedDocument]]]
    # Dense 通道：调用 VectorStore 语义检索，query_vector 支持请求级复用。
    dense_search: (
        Callable[[dict[str, Any], int, list[float] | None], Awaitable[list[Any]]] | None
    ) = None
    # 请求级查询向量编码器（返回 None 表示后端不支持，Dense 回退文本编码）。
    dense_embedder: Callable[[str], Awaitable[list[float] | None]] | None = None
    # Schema 关联图（仅 graph 及以上模式使用）。
    schema_graph: Any | None = None
    # 图谱补全的种子表相关性分数（RRF 分），参与路径排序。
    seed_scores: dict[str, float] = field(default_factory=dict)
    # 额外图谱种子表（如词面同义词通道命中），不参与融合排序但参与补图。
    extra_seed_tables: list[str] = field(default_factory=list)


# 方法作用：构造知识库向量存储语料供给器（get_by_filter 全量授权条目）。
# Args: store - VectorStore 实例；max_docs - 语料上界。
# Returns: corpus_provider 异步函数。
def knowledge_corpus_provider(
    store: Any, max_docs: int = _CORPUS_FETCH_LIMIT
) -> Callable[[dict[str, Any]], Awaitable[list[IndexedDocument]]]:
    async def provider(filters: dict[str, Any]) -> list[IndexedDocument]:
        entries = await store.get_by_filter(filters, limit=max_docs)
        docs: list[IndexedDocument] = []
        for entry in entries or []:
            metadata = dict(getattr(entry, "metadata", {}) or {})
            content = str(getattr(entry, "content", "") or "")
            table_name = str(metadata.get("table_name", "") or "")
            column_name = str(metadata.get("column_name", "") or "")
            tags = str(metadata.get("tags", "") or "")
            category = str(metadata.get("category", "") or "").lower()
            fields: list[tuple[str, str, float]] = [("content", content, _FIELD_WEIGHTS["content"])]
            if table_name:
                fields.append(("table_name", table_name, _FIELD_WEIGHTS["table_name"]))
            if column_name:
                fields.append(("column_name", column_name, _FIELD_WEIGHTS["column_name"]))
            if tags:
                fields.append(("tags", tags, _FIELD_WEIGHTS["tags"]))
            exact_keys: list[str] = []
            if table_name:
                exact_keys.append(f"table:{table_name}")
            if column_name:
                exact_keys.append(f"column:{column_name}")
            if table_name and column_name:
                exact_keys.append(f"tablecolumn:{table_name}.{column_name}")
            if category == "metric":
                metric_code = str(metadata.get("metric_code", "") or metadata.get("code", "") or "")
                if metric_code:
                    exact_keys.append(f"metric:{metric_code}")
            for tag in [tag.strip() for tag in tags.split(",") if tag.strip()]:
                exact_keys.append(f"alias:{tag}")
            docs.append(
                IndexedDocument(
                    doc_id=str(getattr(entry, "id", "") or ""),
                    resource_type=candidate_type_from_metadata(metadata),
                    title=column_name or table_name,
                    content=content,
                    metadata=metadata,
                    fields=[
                        IndexedField(name=name, text=text, weight=weight)
                        for name, text, weight in fields
                    ],
                    exact_keys=exact_keys,
                )
            )
        return docs

    return provider


class HybridRetriever:
    """多通道混合检索编排：Dense + BM25 + Exact → RRF →（图/重排）。"""

    # 方法作用：初始化混合检索编排器。
    # Args: config - 检索配置；bm25_retriever - 可注入的 BM25 检索器（默认按配置创建）。
    # Returns: 无返回值。
    def __init__(self, config: RetrievalConfig, bm25_retriever: Bm25Retriever | None = None) -> None:
        self._config = config
        self._bm25 = bm25_retriever or Bm25Retriever(config.bm25)
        self._exact = ExactRetriever(config.exact)

    # 方法作用：执行一次完整混合检索。
    # Args: query - 检索查询与授权边界；corpus - 语料与通道依赖。
    # Returns: RetrievalResult（候选 + 追踪）。
    # Raises: HybridRetrievalUnavailable - 全部通道失败且开启严格模式。
    async def retrieve(self, query: RetrievalQuery, corpus: HybridCorpus) -> RetrievalResult:
        started = time.perf_counter()
        trace = RetrievalTrace(mode=query.mode)
        filter_groups = query.filter_groups or [{}]
        stats: dict[str, Any] = {}

        channel_lists = await self._run_channels(query, corpus, filter_groups, trace, stats)
        available_channels = {name: items for name, items in channel_lists.items() if items}
        if not available_channels:
            if trace.errors:
                # 存在真实通道异常：这是后端故障，交由调用方按故障策略处理。
                raise HybridRetrievalUnavailable(f"混合检索通道故障: {','.join(trace.errors[:3])}")
            # 全部通道合法空结果（空语料/空命中）：不是故障。
            trace.total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return RetrievalResult(query=query.query, mode=query.mode, trace=trace)

        fused = rrf_fuse(available_channels, self._config.rrf)
        fused = apply_type_quota(fused, self._config.type_quota, self._config.rrf.top_k)
        trace.fused_candidate_count = len(fused)

        if query.mode in ("hybrid_rrf_graph", "hybrid_rrf_graph_rerank", "full"):
            fused = self._expand_by_graph(fused, corpus, trace)

        if query.mode in ("hybrid_rrf_graph_rerank", "full"):
            fused = await self._rerank(query.query, fused, trace)
        else:
            for item in fused:
                item.final_score = item.rrf_score

        result = RetrievalResult(query=query.query, mode=query.mode, trace=trace)
        result.candidates = fused[: query.top_k]
        trace.embedding_stats = {
            key: float(value)
            for key, value in stats.items()
            if isinstance(value, (int, float))
        }
        trace.total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.debug(
            "混合检索完成",
            mode=query.mode,
            channels={name: len(items) for name, items in channel_lists.items()},
            fused=len(fused),
            graph_expanded=len(trace.graph_expanded_tables),
            total_latency_ms=trace.total_latency_ms,
        )
        return result

    # 方法作用：并行执行各检索通道并收集排名列表。
    # Args: query - 检索查询；corpus - 语料依赖；filter_groups - 授权过滤组；trace - 追踪对象；stats - 通道统计。
    # Returns: 通道名到候选列表的映射。
    # 说明: 语料复用采用「先串行预取一轮全部过滤组，再并行跑通道」方案：
    #       相比「首到者加载 + 其他等待 Future」的单飞模式，预取由单协程
    #       写缓存、通道阶段只读，天然无竞态且无需锁；Dense 通道先于预取
    #       启动并行运行，弥补预取串行化的时延。缓存键为过滤组完整内容的
    #       稳定序列化（visibility/tenant_id/owner_user_id/datasource 等全部
    #       参与），不同租户/用户/数据源的过滤组天然不同键，禁止跨键合并。
    async def _run_channels(
        self,
        query: RetrievalQuery,
        corpus: HybridCorpus,
        filter_groups: list[dict[str, Any]],
        trace: RetrievalTrace,
        stats: dict[str, Any],
    ) -> dict[str, list[RetrievalCandidate]]:
        # 请求内语料缓存：键 = 过滤组稳定序列化，值 = 不可变语料快照（tuple，
        # BM25 与 Exact 共享同一快照，通道不得修改）。
        corpus_cache: dict[str, tuple[IndexedDocument, ...]] = {}
        corpus_errors: dict[str, BaseException] = {}
        corpus_timings = {"loads": 0, "hits": 0, "load_ms": 0.0}

        # 方法作用：请求内共享语料加载——同一过滤组只触发一次 corpus_provider。
        # Args: filters - 单个授权过滤组。
        # Returns: 该组授权文档的不可变快照。
        # Raises: 预取阶段已失败的组重放原异常，保持与逐通道直拉一致的故障语义。
        async def load_corpus(filters: dict[str, Any]) -> tuple[IndexedDocument, ...]:
            key = Bm25Retriever._scope_key(filters)
            cached = corpus_cache.get(key)
            if cached is not None:
                corpus_timings["hits"] += 1
                return cached
            error = corpus_errors.get(key)
            if error is not None:
                raise error
            load_started = time.perf_counter()
            docs = tuple(await corpus.corpus_provider(filters or {}))
            corpus_timings["loads"] += 1
            corpus_timings["load_ms"] += (time.perf_counter() - load_started) * 1000
            corpus_cache[key] = docs
            return docs

        # 预取：单协程串行拉取全部过滤组语料；首个失败即止（后续组到达通道时
        # 重放同一异常，与既有「逐组直拉、失败即断」的通道故障语义一致）。
        for filters in filter_groups:
            try:
                await load_corpus(filters)
            except Exception as exc:
                corpus_errors[Bm25Retriever._scope_key(filters)] = exc
                break

        tasks: dict[str, asyncio.Task[list[RetrievalCandidate]]] = {}

        async def run_dense() -> list[RetrievalCandidate]:
            if corpus.dense_search is None:
                return []
            query_vector: list[float] | None = None
            if corpus.dense_embedder is not None:
                query_vector = await corpus.dense_embedder(query.query)
            channel_started = time.perf_counter()
            candidates: list[RetrievalCandidate] = []
            for filters in filter_groups:
                results = await corpus.dense_search(filters, self._config.dense_top_k, query_vector)
                candidates.extend(self._dense_results_to_candidates(results, filters))
                if query_vector is not None:
                    stats.setdefault("dense_vector_reuse_hits", 0)
                    stats["dense_vector_reuse_hits"] += len(results)
            trace.channel_latencies_ms["dense"] = round(
                (time.perf_counter() - channel_started) * 1000, 2
            )
            return candidates

        async def run_bm25() -> list[RetrievalCandidate]:
            channel_started = time.perf_counter()
            candidates = await self._bm25.search(
                query.query, filter_groups, load_corpus, self._config.bm25.top_k, stats
            )
            trace.channel_latencies_ms["bm25"] = round(
                (time.perf_counter() - channel_started) * 1000, 2
            )
            return candidates

        async def run_exact() -> list[RetrievalCandidate]:
            channel_started = time.perf_counter()
            candidates: list[RetrievalCandidate] = []
            for filters in filter_groups:
                docs = await load_corpus(filters)
                candidates.extend(
                    await self._exact.search(query.query, docs, [filters], self._config.exact.top_k)
                )
            trace.channel_latencies_ms["exact"] = round(
                (time.perf_counter() - channel_started) * 1000, 2
            )
            return candidates

        tasks["dense"] = asyncio.ensure_future(run_dense())
        tasks["bm25"] = asyncio.ensure_future(run_bm25())
        tasks["exact"] = asyncio.ensure_future(run_exact())

        channel_lists: dict[str, list[RetrievalCandidate]] = {}
        try:
            for name, task in tasks.items():
                try:
                    channel_lists[name] = await task
                except Exception as exc:
                    channel_lists[name] = []
                    trace.errors.append(f"{name}:{type(exc).__name__}")
                    logger.warning(
                        "混合检索通道失败，降级其他通道",
                        channel=name,
                        error=type(exc).__name__,
                        reason=str(exc)[:120],
                    )
        except BaseException:
            # 整个 retrieve 被取消或外部异常打断时：取消未完成的通道任务，
            # 防止孤儿任务在后台继续执行 BM25 索引重建等重活，其异常也随
            # cancel 语义收敛，不再产生 never-retrieved 告警。
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            raise
        # 语料与索引观测统计：corpus_load_calls 为真实 provider 调用数，
        # corpus_cache_hits 为请求内缓存命中数；index_* 镜像 BM25 索引缓存行为。
        stats["corpus_load_calls"] = corpus_timings["loads"]
        stats["corpus_cache_hits"] = corpus_timings["hits"]
        stats["corpus_load_ms"] = round(corpus_timings["load_ms"], 2)
        stats["index_build_count"] = stats.get("bm25_build_count", 0)
        stats["index_reuse_count"] = stats.get("bm25_reuse_count", 0)
        trace.channel_latencies_ms["corpus_load_ms"] = round(corpus_timings["load_ms"], 2)
        trace.channel_counts = {name: len(items) for name, items in channel_lists.items()}
        return channel_lists

    # 方法作用：把 VectorStore 语义检索结果转换为统一候选。
    # Args: results - VectorStore.search 结果列表；filters - 本组过滤条件。
    # Returns: 候选列表。
    def _dense_results_to_candidates(
        self, results: Sequence[Any], filters: dict[str, Any]
    ) -> list[RetrievalCandidate]:
        candidates: list[RetrievalCandidate] = []
        for rank, result in enumerate(results, start=1):
            metadata = dict(getattr(result, "metadata", {}) or {})
            resource_id = str(getattr(result, "id", "") or "")
            if not resource_id:
                continue
            score = float(getattr(result, "score", 0.0) or 0.0)
            candidate = RetrievalCandidate(
                resource_id=resource_id,
                resource_type=candidate_type_from_metadata(metadata),
                title=str(metadata.get("column_name", "") or metadata.get("table_name", "") or ""),
                content=str(getattr(result, "content", "") or ""),
                metadata=metadata,
                channel_ranks={"dense": rank},
                channel_scores={"dense": score},
                match_reasons=["dense"],
                visibility=str(metadata.get("visibility", "") or filters.get("visibility", "")),
                tenant_id=metadata.get("tenant_id"),
                owner_user_id=metadata.get("owner_user_id"),
                version=str(metadata.get("document_version", "") or ""),
            )
            candidates.append(candidate)
        return candidates

    # 方法作用：对表类候选执行 Schema Graph 多跳补全，桥接表作为新候选并入。
    # Args: fused - RRF 融合后的候选；corpus - 语料依赖；trace - 追踪对象。
    # Returns: 补全后的候选列表。
    def _expand_by_graph(
        self,
        fused: list[RetrievalCandidate],
        corpus: HybridCorpus,
        trace: RetrievalTrace,
    ) -> list[RetrievalCandidate]:
        if corpus.schema_graph is None:
            return fused
        table_candidates = [item for item in fused if item.resource_type == "table"]
        candidate_titles = [item.title or item.resource_id for item in table_candidates]
        seed_tables = list(candidate_titles)
        seen_seeds = {title.casefold() for title in seed_tables}
        for extra in corpus.extra_seed_tables:
            folded = str(extra or "").casefold()
            if folded and folded not in seen_seeds:
                seen_seeds.add(folded)
                seed_tables.append(str(extra))
        if not seed_tables:
            return fused
        seed_scores = {
            (item.title or item.resource_id): item.rrf_score for item in table_candidates
        }
        seed_scores.update(corpus.seed_scores)
        try:
            paths = corpus.schema_graph.find_join_paths(seed_tables, self._config.graph, seed_scores)
        except Exception as exc:
            trace.errors.append(f"graph:{type(exc).__name__}")
            logger.warning(
                "Schema 图谱补全失败，保留融合结果",
                error=type(exc).__name__,
                reason=str(exc)[:120],
            )
            return fused
        trace.graph_path_count = len(paths)
        existing_titles = {item.title.lower() for item in table_candidates if item.title}
        max_rrf = max((item.rrf_score for item in fused), default=0.0) or 1.0
        # 1) 路径挂载到已有表候选。
        by_title: dict[str, RetrievalCandidate] = {
            item.title.lower(): item for item in table_candidates if item.title
        }
        for path in paths:
            for table in path.tables:
                candidate = by_title.get(table.lower())
                if candidate is not None and path not in candidate.join_paths:
                    candidate.join_paths.append(path)
        # 2) 桥接表补全为新候选（图证据来源，得分按路径强度折算）。
        expanded: list[RetrievalCandidate] = list(fused)
        for path in paths:
            for table in path.tables:
                if table.lower() in existing_titles:
                    continue
                bridge = RetrievalCandidate(
                    resource_id=f"graph:{table.lower()}",
                    resource_type="table",
                    title=table,
                    content=str(getattr(corpus.schema_graph, "table_description", lambda _t: "")(table)),
                    metadata={"source": "schema_graph_bridge"},
                    channel_ranks={},
                    channel_scores={},
                    rrf_score=round(max_rrf * path.score * 0.6, 6),
                    match_reasons=[f"graph_bridge:hops={path.hops}"],
                )
                bridge.join_paths.append(path)
                expanded.append(bridge)
                existing_titles.add(table.lower())
                trace.graph_expanded_tables.append(table)
        expanded.sort(key=lambda item: (-item.rrf_score, item.resource_id))
        return expanded

    # 方法作用：对融合候选执行统一重排（重排器内部自带降级），并按类型配额归并。
    # Args: query_text - 用户查询；fused - 融合候选；trace - 追踪对象。
    # Returns: 重排后的候选列表。
    async def _rerank(
        self, query_text: str, fused: list[RetrievalCandidate], trace: RetrievalTrace
    ) -> list[RetrievalCandidate]:
        from src.knowledge.reranker import create_reranker

        reranker = create_reranker(self._config.reranker)
        ranked = await reranker.rank(query_text, fused, self._config.reranker.top_n)
        trace.rerank_method = str(
            ranked[0].metadata.get("rerank_method", reranker.name) if ranked else reranker.name
        )
        trace.rerank_candidate_count = len(ranked)
        # 重排分数跨类型不可比：按类型配额保持轮转归并（保持 rerank 序），
        # 防止表类 path_bonus 把知识/指标挤出最终窗口（spec/62 §6）。
        return apply_type_quota(
            ranked, self._config.type_quota, self._config.rrf.top_k, preserve_order=True
        )
