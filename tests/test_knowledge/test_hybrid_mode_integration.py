"""混合检索模式端到端集成测试（spec/62）。

覆盖：search_knowledge 多通道召回与 ACL、SchemaManager 混合筛选 +
Schema Graph 桥接表补全、模式切换（baseline 行为保持兼容）。
默认不调用远程 LLM；向量存储用确定性内存替身。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import src.knowledge.retrieval as retrieval_module
from src.datasource.schema_snapshot import SchemaSnapshot, TableRelation
from src.knowledge.asset_models import Evidence
from src.knowledge.bm25_retriever import IndexedDocument, IndexedField
from src.knowledge.retrieval_contracts import RetrievalConfig


# 构造确定性的内存向量存储替身：search 返回预置结果，get_by_filter 返回全量条目。
# Args: entries - 全量知识条目；search_results - (query_key, filters.visibility) → 结果。
# Returns: 替身 store。
def _fake_store(entries: list[dict[str, Any]], search_results: dict[tuple[str, str], list[dict]]) -> Any:
    class _FakeStore:
        search_calls: list[dict[str, Any]] = []

        async def search(
            self,
            query: str,
            top_k: int = 5,
            filters: dict[str, Any] | None = None,
            *,
            query_vector: list[float] | None = None,
        ) -> list[Any]:
            self.search_calls.append({"filters": dict(filters or {}), "query_vector": query_vector})
            key = (query[:6], str((filters or {}).get("visibility", "")))
            results = search_results.get(key, [])
            return [
                SimpleNamespace(
                    id=item["id"],
                    content=item["content"],
                    metadata=dict(item["metadata"]),
                    score=item.get("score", 0.8),
                )
                for item in results[: max(1, top_k)]
            ]

        async def get_by_filter(
            self, filters: dict[str, Any] | None = None, limit: int = 100
        ) -> list[Any]:
            visibility = str((filters or {}).get("visibility", ""))
            matched = [
                entry
                for entry in entries
                if not visibility or str(entry["metadata"].get("visibility", "")) == visibility
            ]
            return [
                SimpleNamespace(
                    id=entry["id"],
                    content=entry["content"],
                    metadata=dict(entry["metadata"]),
                )
                for entry in matched[: max(1, limit)]
            ]

        async def embed_query(self, text: str) -> list[float] | None:
            return None

        def embedding_fingerprint(self) -> str:
            return "fake-store"

    return _FakeStore()


# 构造混合检索测试配置（固定参数，避免读全局配置）。
# Args: mode - 逻辑模式。
# Returns: (HybridRetriever, RetrievalConfig)。
def _test_runtime(mode: str) -> tuple[Any, RetrievalConfig]:
    from src.knowledge.hybrid_retriever import HybridRetriever
    from src.knowledge.retrieval_contracts import (
        Bm25Config,
        ExactMatchConfig,
        RrfFusionConfig,
    )

    config = RetrievalConfig(
        mode=mode,  # type: ignore[arg-type]
        dense_top_k=10,
        rrf=RrfFusionConfig(k=60, top_k=50),
        bm25=Bm25Config(top_k=10, max_docs=1000),
        exact=ExactMatchConfig(top_k=10),
    )
    return HybridRetriever(config), config


class TestSearchKnowledgeHybridMode:
    """覆盖 search_knowledge 在 hybrid 模式下的多通道召回与权限边界。"""

    # 构造语料与替身 store。
    # Args: 无。
    # Returns: (entries, store)。
    @staticmethod
    def _corpus_and_store() -> tuple[list[dict[str, Any]], Any]:
        entries = [
            {
                "id": "kb-gmv",
                "content": "GMV 定义：已支付订单金额总和，不含退款",
                "metadata": {
                    "visibility": "system",
                    "category": "metric",
                    "source": "manual_doc",
                    "metric_code": "gmv",
                },
            },
            {
                "id": "kb-refund",
                "content": "退款规则：退款订单不计入销售额",
                "metadata": {"visibility": "system", "category": "business_rule", "source": "manual_doc"},
            },
            {
                "id": "kb-private-tenant2",
                "content": "租户2私有口径：内部渠道 GMV 另算",
                "metadata": {"visibility": "private", "tenant_id": 2, "owner_user_id": 9, "category": "general"},
            },
            {
                "id": "kb-weather",
                "content": "天气预报数据集说明",
                "metadata": {"visibility": "system", "category": "general", "source": "manual_doc"},
            },
        ]
        search_results = {
            ("统计GMV", "system"): [
                {"id": "kb-gmv", "content": entries[0]["content"], "metadata": entries[0]["metadata"], "score": 0.9},
                {"id": "kb-refund", "content": entries[1]["content"], "metadata": entries[1]["metadata"], "score": 0.7},
            ],
            ("统计GMV", "tenant"): [],
            ("统计GMV", "private"): [],
        }
        return entries, _fake_store(entries, search_results)

    # 验证 hybrid 模式：Dense + BM25 + Exact 多通道合并，BM25 独立召回未进 Dense 的条目。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_hybrid_mode_multi_channel_recall(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        entries, store = self._corpus_and_store()
        monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: "hybrid_rrf")
        monkeypatch.setattr(
            retrieval_module, "_get_hybrid_runtime", lambda _settings: _test_runtime("hybrid_rrf")
        )
        monkeypatch.setattr(
            retrieval_module, "build_accessible_knowledge_filters", lambda **kwargs: [
                {"visibility": "system"},
                {"visibility": "tenant", "tenant_id": 1},
                {"visibility": "private", "tenant_id": 1, "owner_user_id": 1},
            ]
        )
        # Act
        results = await retrieval_module.search_knowledge(store, "统计GMV", top_k=8)
        # Assert
        assert isinstance(results, list) and all(isinstance(item, Evidence) for item in results)
        result_ids = [item.source_id for item in results]
        assert "kb-gmv" in result_ids
        assert "kb-refund" in result_ids
        # BM25/Exact 独立通道生效：channel_ranks 元数据可追溯
        gmv = next(item for item in results if item.source_id == "kb-gmv")
        assert set(gmv.metadata.get("channel_ranks", {})) & {"bm25", "exact", "dense"}

    # 验证 hybrid 模式权限隔离：其他租户私有条目不可见。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_hybrid_mode_tenant_isolation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        entries, store = self._corpus_and_store()
        monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: "hybrid_rrf")
        monkeypatch.setattr(
            retrieval_module, "_get_hybrid_runtime", lambda _settings: _test_runtime("hybrid_rrf")
        )
        # Act
        results = await retrieval_module.search_knowledge(store, "统计GMV", top_k=20)
        # Assert
        result_ids = [item.source_id for item in results]
        assert "kb-private-tenant2" not in result_ids

    # 验证 hybrid 模式全通道故障在 fail_on_backend_error 下抛 KnowledgeBackendUnavailable。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_hybrid_mode_backend_failure_strict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        class _BrokenStore:
            async def search(self, *args, **kwargs):
                raise RuntimeError("vector down")

            async def get_by_filter(self, *args, **kwargs):
                raise RuntimeError("corpus down")

        monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: "hybrid_rrf")
        monkeypatch.setattr(
            retrieval_module, "_get_hybrid_runtime", lambda _settings: _test_runtime("hybrid_rrf")
        )
        monkeypatch.setattr(
            retrieval_module, "build_accessible_knowledge_filters", lambda **kwargs: [
                {"visibility": "system"},
            ]
        )
        # Act / Assert
        with pytest.raises(retrieval_module.KnowledgeBackendUnavailable):
            await retrieval_module.search_knowledge(
                _BrokenStore(), "统计GMV", top_k=5, fail_on_backend_error=True
            )


class TestSchemaHybridFiltering:
    """覆盖 SchemaManager 混合筛选与 Schema Graph 桥接补全。"""

    # 构造 40 张表的快照：departments→employees→orders FK 链 + 大量无关表。
    # Args: 无。
    # Returns: SchemaSnapshot。
    @staticmethod
    def _big_snapshot() -> SchemaSnapshot:
        from src.datasource.schema_snapshot import ColumnInfo, TableSchema

        tables: list[TableSchema] = []
        core = {
            "departments": (
                "部门表",
                [ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("dept_name", "VARCHAR", comment="部门名称")],
                [TableRelation(target_table="employees", join_key="id", relation_type="many_to_one", target_column="department_id")],
            ),
            "employees": (
                "员工表",
                [
                    ColumnInfo("id", "INT", is_primary_key=True),
                    ColumnInfo("department_id", "INT"),
                    ColumnInfo("emp_name", "VARCHAR"),
                ],
                [TableRelation(target_table="orders", join_key="id", relation_type="many_to_one", target_column="employee_id")],
            ),
            "orders": (
                "订单表",
                [
                    ColumnInfo("id", "INT", is_primary_key=True),
                    ColumnInfo("employee_id", "INT"),
                    ColumnInfo("amount", "DECIMAL", comment="订单金额"),
                ],
                [],
            ),
        }
        for index in range(37):
            tables.append(
                TableSchema(
                    f"misc_{index:02d}",
                    description=f"无关表 {index}",
                    columns=[ColumnInfo("id", "INT")],
                )
            )
        for name, (description, columns, relations) in core.items():
            tables.append(TableSchema(name, description=description, columns=columns, relations=relations))
        return SchemaSnapshot(tables)

    # 构造 SchemaManager 测试实例（无外部缓存依赖）。
    # Args: 无。
    # Returns: SchemaManager。
    @staticmethod
    def _manager() -> Any:
        from src.knowledge.schema_manager import SchemaManager

        return SchemaManager(datasource_cache=SimpleNamespace())

    # 验证 hybrid_rrf_graph 模式：BM25/词面召回 departments/orders，图补全桥接表 employees。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_graph_mode_completes_bridge_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        manager = self._manager()
        snapshot = self._big_snapshot()
        monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: "hybrid_rrf_graph")
        monkeypatch.setattr(
            retrieval_module, "_get_hybrid_runtime", lambda _settings: _test_runtime("hybrid_rrf_graph")
        )

        class _EmptyVectorStore:
            async def search(self, *args, **kwargs):
                return []

            async def embed_query(self, text):
                return None

            def embedding_fingerprint(self):
                return "empty"

        import src.memory.vector_store as vector_store_module

        async def _fake_get_store():
            return _EmptyVectorStore()

        monkeypatch.setattr(vector_store_module, "get_vector_store", _fake_get_store)
        # Act
        filtered = await manager._filter_relevant_tables(
            snapshot, "统计每个部门的销售总额", "ecommerce", tenant_id=1
        )
        # Assert：三表核心链路全部保留（departments/orders 由词面/内容命中，employees 由图补全）
        names = {table.name for table in filtered.tables}
        assert {"departments", "orders"} <= names
        assert "employees" in names
        assert len(filtered.tables) < len(snapshot.tables)
        # JOIN 路径写入请求级 ContextVar
        from src.knowledge.schema_manager import get_request_join_paths

        paths = get_request_join_paths()
        assert paths, "图补全路径必须写入请求级传递通道"
        all_path_tables = {table.lower() for path in paths for table in path.tables}
        assert "employees" in all_path_tables

    # 验证 baseline 模式行为保持：语义搜索失败回退全量快照，JOIN 路径为空。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_baseline_mode_returns_all_tables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        manager = self._manager()
        snapshot = self._big_snapshot()
        monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: "baseline")

        class _EmptyVectorStore:
            async def search(self, *args, **kwargs):
                return []

        import src.memory.vector_store as vector_store_module

        async def _fake_get_store():
            return _EmptyVectorStore()

        monkeypatch.setattr(vector_store_module, "get_vector_store", _fake_get_store)
        # Act
        filtered = await manager._filter_relevant_tables(
            snapshot, "统计每个部门的销售总额", "ecommerce", tenant_id=1
        )
        # Assert：baseline 语义搜索失败 → 回退全量（既有兜底行为）
        assert len(filtered.tables) == len(snapshot.tables)
        from src.knowledge.schema_manager import get_request_join_paths

        assert get_request_join_paths() == []

    # 验证 hybrid 模式异常时回退 baseline 管线（不阻塞 Schema 获取）。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_hybrid_failure_falls_back_to_baseline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        manager = self._manager()
        snapshot = self._big_snapshot()
        monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: "hybrid_rrf")

        # 让混合筛选入口直接抛异常
        async def _broken(*args, **kwargs):
            raise RuntimeError("hybrid exploded")

        monkeypatch.setattr(manager, "_hybrid_filter_tables", _broken)

        class _EmptyVectorStore:
            async def search(self, *args, **kwargs):
                return []

        import src.memory.vector_store as vector_store_module

        async def _fake_get_store():
            return _EmptyVectorStore()

        monkeypatch.setattr(vector_store_module, "get_vector_store", _fake_get_store)
        # Act
        filtered = await manager._filter_relevant_tables(
            snapshot, "统计每个部门的销售总额", "ecommerce", tenant_id=1
        )
        # Assert：回退 baseline 后语义搜索失败兜底为全量
        assert len(filtered.tables) == len(snapshot.tables)


class TestCorpusReuse:
    """覆盖请求内语料缓存复用、过滤组隔离与观测统计（spec/62 §4 语料共享）。"""

    # 构造按 visibility 产出语料的计数 provider。
    # Args: calls - 记录每次 provider 收到的过滤组。
    # Returns: 异步 corpus_provider。
    @staticmethod
    def _counting_provider(calls: list[dict[str, Any]]) -> Any:
        async def provider(filters: dict[str, Any]) -> tuple[IndexedDocument, ...]:
            calls.append(dict(filters or {}))
            visibility = str((filters or {}).get("visibility", ""))
            if visibility == "tenant":
                return (
                    IndexedDocument(
                        doc_id="kb-tenant-doc",
                        resource_type="knowledge",
                        title="退款口径",
                        content="退款规则：退款订单不计入销售额",
                        metadata={"visibility": "tenant", "tenant_id": 1, "category": "business_rule"},
                        fields=[IndexedField(name="content", text="退款规则：退款订单不计入销售额", weight=1.0)],
                        exact_keys=["alias:退款"],
                    ),
                )
            return (
                IndexedDocument(
                    doc_id="kb-system-doc",
                    resource_type="metric",
                    title="GMV",
                    content="GMV 定义：已支付订单金额总和，不含退款",
                    metadata={"visibility": "system", "category": "metric", "metric_code": "gmv"},
                    fields=[IndexedField(name="content", text="GMV 定义：已支付订单金额总和，不含退款", weight=1.0)],
                    exact_keys=["metric:gmv"],
                ),
            )

        return provider

    # 验证 hybrid 模式多过滤组下单次请求语料只加载一次（N 组 → N 次）。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_corpus_loaded_once_per_filter_group(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange：3 个授权过滤组，统计 get_by_filter 调用次数。
        entries, store = TestSearchKnowledgeHybridMode._corpus_and_store()
        get_by_filter_calls: list[dict[str, Any]] = []
        original_get_by_filter = store.get_by_filter

        async def counting_get_by_filter(filters: dict[str, Any] | None = None, limit: int = 100) -> list[Any]:
            get_by_filter_calls.append(dict(filters or {}))
            return await original_get_by_filter(filters, limit)

        store.get_by_filter = counting_get_by_filter
        monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: "hybrid_rrf")
        monkeypatch.setattr(
            retrieval_module, "_get_hybrid_runtime", lambda _settings: _test_runtime("hybrid_rrf")
        )
        monkeypatch.setattr(
            retrieval_module, "build_accessible_knowledge_filters", lambda **kwargs: [
                {"visibility": "system"},
                {"visibility": "tenant", "tenant_id": 1},
                {"visibility": "private", "tenant_id": 1, "owner_user_id": 1},
            ]
        )
        # Act
        results = await retrieval_module.search_knowledge(store, "统计GMV", top_k=8)
        # Assert：3 组只拉取 3 次（修复前 BM25 与 Exact 各拉一轮 = 6 次），
        # 且各组的过滤键互不合并。
        assert len(get_by_filter_calls) == 3
        keys = {tuple(sorted(call.items())) for call in get_by_filter_calls}
        assert len(keys) == 3
        # 语料复用不丢命中。
        assert "kb-gmv" in [item.source_id for item in results]

    # 验证 HybridRetriever stats 字段：corpus_load_calls/corpus_cache_hits/
    # index_build_count/index_reuse_count 与 corpus_load_ms 观测。
    # Args: 无。
    # Returns: 无。
    async def test_hybrid_stats_report_corpus_reuse_and_index_counts(self) -> None:
        # Arrange：2 个过滤组，直接驱动 HybridRetriever。
        from src.knowledge.hybrid_retriever import HybridCorpus, HybridRetriever
        from src.knowledge.retrieval_contracts import RetrievalQuery

        provider_calls: list[dict[str, Any]] = []
        provider = self._counting_provider(provider_calls)
        retriever = HybridRetriever(_test_runtime("hybrid_rrf")[1])
        corpus = HybridCorpus(corpus_provider=provider)
        filter_groups = [{"visibility": "system"}, {"visibility": "tenant", "tenant_id": 1}]
        query = RetrievalQuery(query="GMV 退款", filter_groups=filter_groups, mode="hybrid_rrf", top_k=10)

        # Act
        result = await retriever.retrieve(query, corpus)

        # Assert：N 组 → N 次 provider 调用（而非 2N）；通道阶段全部命中请求内缓存。
        assert len(provider_calls) == 2
        stats = result.trace.embedding_stats
        assert stats["corpus_load_calls"] == 2
        assert stats["corpus_cache_hits"] == 4  # bm25 + exact 各 2 组全部复用
        assert stats["index_build_count"] == 2  # 每个过滤组各建一个索引
        assert stats["index_reuse_count"] == 0
        assert "corpus_load_ms" in result.trace.channel_latencies_ms
        # 语料复用不丢命中：两个组的文档都被召回。
        hit_ids = {item.resource_id for item in result.candidates}
        assert {"kb-system-doc", "kb-tenant-doc"} <= hit_ids

    # 验证不同过滤组（不同租户）各自加载且互不污染。
    # Args: 无。
    # Returns: 无。
    async def test_distinct_filter_groups_load_and_isolate_separately(self) -> None:
        # Arrange：两个租户组，provider 按租户返回各自语料。
        from src.knowledge.hybrid_retriever import HybridCorpus, HybridRetriever
        from src.knowledge.retrieval_contracts import RetrievalQuery

        provider_calls: list[dict[str, Any]] = []

        async def provider(filters: dict[str, Any]) -> tuple[IndexedDocument, ...]:
            provider_calls.append(dict(filters or {}))
            tenant_id = int((filters or {}).get("tenant_id", 0))
            return (
                IndexedDocument(
                    doc_id=f"kb-t{tenant_id}",
                    resource_type="metric",
                    title=f"t{tenant_id} GMV",
                    content=f"租户{tenant_id}的GMV口径",
                    metadata={
                        "visibility": "tenant",
                        "tenant_id": tenant_id,
                        "category": "metric",
                        "metric_code": "gmv",
                    },
                    fields=[IndexedField(name="content", text=f"租户{tenant_id}的GMV口径", weight=1.0)],
                    exact_keys=["metric:gmv"],
                ),
            )

        retriever = HybridRetriever(_test_runtime("hybrid_rrf")[1])
        corpus = HybridCorpus(corpus_provider=provider)
        filter_groups = [
            {"visibility": "tenant", "tenant_id": 1},
            {"visibility": "tenant", "tenant_id": 2},
        ]
        query = RetrievalQuery(query="GMV", filter_groups=filter_groups, mode="hybrid_rrf", top_k=10)

        # Act
        result = await retriever.retrieve(query, corpus)

        # Assert：每组按自己的过滤内容加载（不同租户天然不同缓存键），
        # 各组语料只召回各自租户文档，互不污染。
        assert len(provider_calls) == 2
        assert {call["tenant_id"] for call in provider_calls} == {1, 2}
        stats = result.trace.embedding_stats
        assert stats["corpus_load_calls"] == 2
        assert stats["corpus_cache_hits"] == 4
        hit_ids = [item.resource_id for item in result.candidates]
        assert "kb-t1" in hit_ids and "kb-t2" in hit_ids
