"""BM25 索引与作用域检索器测试。

覆盖功能点：
- 标准 Okapi BM25 打分公式精确值与字段加权；
- 共享 tokenizer 分词（snake_case/camelCase 拆分 + 中文二元组）；
- metadata 过滤（等值 + not: 前缀、多租户）；
- 增量更新、删除与版本递增、max_docs 上界；
- Bm25Retriever 指纹缓存复用、组间合并去重、异常传播与 LRU 淘汰。
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from src.knowledge.bm25_retriever import (
    Bm25Config,
    Bm25Index,
    Bm25Retriever,
    IndexedDocument,
    IndexedField,
    metadata_matches_filters,
)


# 方法作用：构造测试用索引文档的便捷工厂。
# Args: doc_id - 稳定资源 ID；其余字段透传给 IndexedDocument。
# Returns: IndexedDocument 实例。
def _doc(
    doc_id: str,
    *,
    resource_type: str = "table",
    title: str = "",
    content: str = "",
    metadata: dict[str, Any] | None = None,
    fields: list[IndexedField] | None = None,
    exact_keys: list[str] | None = None,
) -> IndexedDocument:
    return IndexedDocument(
        doc_id=doc_id,
        resource_type=resource_type,
        title=title,
        content=content,
        metadata=metadata or {},
        fields=fields or [],
        exact_keys=exact_keys or [],
    )


class TestBm25Index:
    """覆盖 BM25 索引构建、打分、过滤与增量维护（对应 bm25_retriever 功能点）。"""

    def test_metadata_matches_filters_equality_and_not_prefix(self):
        """等值过滤与 not: 前缀（键级/值级）都应按 normalize 语义工作。"""
        # Arrange
        metadata = {"visibility": "tenant", "tenant_id": 3, "datasource": "demo"}
        # Act / Assert
        assert metadata_matches_filters(metadata, {"visibility": "tenant"}) is True
        assert metadata_matches_filters(metadata, {"visibility": "not:system"}) is True
        assert metadata_matches_filters(metadata, {"visibility": "not:tenant"}) is False
        assert metadata_matches_filters(metadata, {"not:visibility": "tenant"}) is False
        assert metadata_matches_filters(metadata, {"tenant_id": "3"}) is True
        assert metadata_matches_filters(metadata, {"datasource": ""}) is False
        assert metadata_matches_filters(metadata, None) is True
        assert metadata_matches_filters(metadata, {}) is True

    def test_bm25_score_matches_okapi_formula(self):
        """打分应精确符合标准 Okapi BM25 公式（手算验证）。"""
        # Arrange
        index = Bm25Index(Bm25Config(k1=1.5, b=0.75))
        index.rebuild([
            _doc("d1", content="gmv report"),
            _doc("d2", content="gmv gmv amount"),
        ])
        # N=2, avgdl=2.5, df(gmv)=2 → idf=ln(1.2)。
        idf = math.log((2 - 2 + 0.5) / (2 + 0.5) + 1.0)
        expected_d1 = idf * (1 * (1.5 + 1)) / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 2.5))
        expected_d2 = idf * (2 * (1.5 + 1)) / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2.5))

        # Act
        results = index.search("gmv", top_k=5)

        # Assert
        assert [item.resource_id for item in results] == ["d2", "d1"]
        assert results[0].channel_scores["bm25"] == pytest.approx(1.0)
        assert results[1].channel_scores["bm25"] == pytest.approx(expected_d1 / expected_d2)
        assert results[1].channel_ranks == {"bm25": 2}

    def test_field_weight_boosts_table_name_hits(self):
        """字段权重应按 tf×权重放大：表名字段命中分值应为正文命中的 3 倍。"""
        # Arrange
        index = Bm25Index(Bm25Config())
        index.rebuild([
            _doc(
                "doc_a",
                fields=[
                    IndexedField(name="table_name", text="orders", weight=3.0),
                    IndexedField(name="content", text="alpha beta", weight=1.0),
                ],
            ),
            _doc("doc_b", fields=[IndexedField(name="content", text="orders alpha beta")]),
        ])

        # Act
        results = index.search("orders", top_k=5)

        # Assert
        assert results[0].resource_id == "doc_a"
        assert results[0].channel_scores["bm25"] == pytest.approx(1.0)
        # tf 饱和下的得分比：(3×2.5/(3+1.5)) / (1×2.5/(1+1.5)) = 5/3。
        expected_ratio = (3 * 2.5 / (3 + 1.5)) / (1 * 2.5 / (1 + 1.5))
        ratio = results[0].channel_scores["bm25"] / results[1].channel_scores["bm25"]
        assert ratio == pytest.approx(expected_ratio)

    def test_snake_case_and_camel_case_subword_hits(self):
        """完整词面命中 + snake_case 子词拆分命中，缩写 GMV 原样命中。"""
        # Arrange
        index = Bm25Index(Bm25Config())
        index.rebuild([
            _doc("col", resource_type="column", content="customerName 客户名称字段"),
            _doc("metric", resource_type="metric", content="GMV 全网成交额"),
            _doc("col2", resource_type="column", content="order_amount 订单金额"),
        ])

        # Act
        by_customer = index.search("customerName", top_k=5)
        by_gmv = index.search("GMV", top_k=5)
        # 查询子词 order 应命中 order_amount 的 snake_case 拆分词。
        by_subword = index.search("order", top_k=5)
        by_amount = index.search("order_amount", top_k=5)

        # Assert
        assert by_customer[0].resource_id == "col"
        assert by_gmv[0].resource_id == "metric"
        assert by_subword[0].resource_id == "col2"
        assert by_amount[0].resource_id == "col2"

    def test_chinese_bigram_query_ranks_full_overlap_first(self):
        """中文二元组查询：完整覆盖查询词面的文档应排在部分重叠之前。"""
        # Arrange
        index = Bm25Index(Bm25Config())
        index.rebuild([
            _doc("paid", resource_type="knowledge", content="已支付订单统计口径"),
            _doc("unpaid", resource_type="knowledge", content="未支付订单金额"),
        ])

        # Act
        results = index.search("已支付订单", top_k=5)

        # Assert
        assert results[0].resource_id == "paid"
        assert results[0].channel_scores["bm25"] == pytest.approx(1.0)
        assert len(results) == 2

    def test_not_prefix_and_tenant_filters_applied_per_document(self):
        """过滤必须逐文档生效：高分文档不满足条件也应被排除。"""
        # Arrange
        index = Bm25Index(Bm25Config())
        index.rebuild([
            _doc("t1", content="gmv 口径 口径", metadata={"visibility": "tenant", "tenant_id": 1}),
            _doc("s1", content="gmv 口径", metadata={"visibility": "system"}),
        ])

        # Act
        tenant_only = index.search("gmv", filters={"visibility": "tenant", "tenant_id": 1})
        not_system = index.search("gmv", filters={"visibility": "not:system"})
        not_tenant = index.search("gmv", filters={"not:visibility": "tenant"})

        # Assert
        assert [item.resource_id for item in tenant_only] == ["t1"]
        assert [item.resource_id for item in not_system] == ["t1"]
        assert [item.resource_id for item in not_tenant] == ["s1"]

    def test_search_boundary_empty_query_empty_corpus_zero_score(self):
        """空查询、空语料与无命中词条都应返回空列表。"""
        # Arrange
        index = Bm25Index(Bm25Config())

        # Act / Assert
        assert index.search("gmv") == []
        index.rebuild([_doc("d1", content="报告正文")])
        assert index.search("") == []
        assert index.search("   ") == []
        assert index.search("不存在的词条组合") == []

    def test_candidate_metadata_and_permission_fields_carried(self):
        """候选应携带 visibility/tenant_id/owner_user_id/version 与命中词条。"""
        # Arrange
        index = Bm25Index(Bm25Config())
        index.rebuild([
            _doc(
                "orders",
                resource_type="table",
                title="orders",
                content="订单主表",
                metadata={
                    "visibility": "tenant",
                    "tenant_id": 7,
                    "owner_user_id": 9,
                    "document_version": "v3",
                },
                fields=[
                    IndexedField(name="table_name", text="orders", weight=3.0),
                    IndexedField(name="content", text="订单主表 gmv", weight=1.0),
                ],
            ),
        ])

        # Act
        results = index.search("orders gmv", top_k=5)

        # Assert
        assert len(results) == 1
        candidate = results[0]
        assert candidate.visibility == "tenant"
        assert candidate.tenant_id == 7
        assert candidate.owner_user_id == 9
        assert candidate.version == "v3"
        assert candidate.resource_type == "table"
        assert 0 < len(candidate.match_reasons) <= 5
        assert "orders" in candidate.match_reasons

    def test_incremental_update_removal_and_version_bump(self):
        """增量替换与删除都应递增版本号并同步倒排结构。"""
        # Arrange
        index = Bm25Index(Bm25Config())
        index.rebuild([_doc("d1", content="alpha beta")])
        version_after_rebuild = index.version

        # Act
        index.add_or_replace(_doc("d2", content="gamma"))
        after_add = (index.version, index.doc_count, len(index.search("gamma")))
        index.add_or_replace(_doc("d2", content="delta"))
        after_replace = (index.version, index.doc_count, index.search("gamma"), len(index.search("delta")))
        index.remove_docs(["d1", "missing"])
        after_remove = (index.version, index.doc_count, index.search("alpha"))

        # Assert
        assert after_add[0] == version_after_rebuild + 1
        assert after_add[1] == 2 and after_add[2] == 1
        # 替换后旧词条不再命中，新词条命中，doc_count 不变。
        assert after_replace[0] == version_after_rebuild + 2
        assert after_replace[1] == 2 and after_replace[2] == [] and after_replace[3] == 1
        # 删除真实存在的文档才递增版本号，倒排同步清理。
        assert after_remove == (version_after_rebuild + 3, 1, [])

    def test_clear_resets_index_and_bumps_version_once(self):
        """clear 应清空文档并在存在文档时只递增一次版本号。"""
        # Arrange
        index = Bm25Index(Bm25Config())
        index.rebuild([_doc("d1", content="alpha")])
        version_before = index.version

        # Act
        index.clear()
        after_clear = (index.version, index.doc_count, index.search("alpha"))
        index.clear()
        after_second_clear = (index.version, index.doc_count)

        # Assert
        assert after_clear == (version_before + 1, 0, [])
        assert after_second_clear == (version_before + 1, 0)

    def test_max_docs_keeps_newest_by_update_time_then_input_order(self):
        """超出 max_docs 时按更新时间保留最新；无更新时间按传入顺序保留。"""
        # Arrange
        index = Bm25Index(Bm25Config(max_docs=2))
        with_time = [
            _doc("old", content="a", metadata={"updated_at": "2024-01-01"}),
            _doc("newest", content="b", metadata={"updated_at": "2025-06-01"}),
            _doc("older", content="c", metadata={"updated_at": "2023-01-01"}),
            _doc("no_time", content="d"),
        ]
        without_time = [_doc("a", content="w1"), _doc("b", content="w2"), _doc("c", content="w3")]

        # Act
        index.rebuild(with_time)
        kept_by_time = index.doc_count
        found_time = {item.resource_id for item in index.search("a b c d", top_k=10)}
        index.rebuild(without_time)
        found_order = [item.resource_id for item in index.search("w1 w2 w3", top_k=10)]

        # Assert
        assert kept_by_time == 2
        assert found_time == {"newest", "old"}
        assert len(found_order) == 2
        assert found_order == ["a", "b"]


class TestBm25Retriever:
    """覆盖作用域缓存复用、组间合并去重、异常传播与 LRU 淘汰。"""

    @staticmethod
    def _provider(docs: list[IndexedDocument], calls: list[dict[str, Any]]):
        # 方法作用：构造记录调用次数的语料工厂。
        async def _provide(filters: dict[str, Any]) -> list[IndexedDocument]:
            calls.append(dict(filters or {}))
            return list(docs)

        return _provide

    async def test_fingerprint_unchanged_reuses_index_without_rebuild(self):
        """指纹不变时应复用已构建索引：build_count 不增、reuse_count 递增。"""
        # Arrange
        docs = [
            _doc("orders", content="orders 订单", metadata={"document_version": "v1", "visibility": "tenant"}),
            _doc("users", content="users 用户", metadata={"document_version": "v1", "visibility": "tenant"}),
        ]
        calls: list[dict[str, Any]] = []
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant"}]
        stats: dict[str, Any] = {}

        # Act
        first = await retriever.search("orders", filters, self._provider(docs, calls), top_k=5, stats=stats)
        build_after_first = stats["bm25_build_count"]
        second = await retriever.search("orders", filters, self._provider(docs, calls), top_k=5, stats=stats)

        # Assert
        assert build_after_first == 1
        assert stats["bm25_reuse_count"] == 1
        assert len(calls) == 2
        assert [item.resource_id for item in first] == ["orders"]
        assert [item.resource_id for item in second] == ["orders"]
        assert stats["bm25_doc_count"] == 4
        assert stats["bm25_latency_ms"] > 0

    async def test_fingerprint_change_triggers_rebuild_and_new_content_visible(self):
        """语料指纹变化（版本更新）时应重建索引并反映新内容。"""
        # Arrange
        docs_v1 = [_doc(
            "orders", content="orders 旧描述",
            metadata={"document_version": "v1", "visibility": "tenant"},
        )]
        docs_v2 = [_doc(
            "orders", content="orders 新描述 refund",
            metadata={"document_version": "v2", "visibility": "tenant"},
        )]
        calls: list[dict[str, Any]] = []
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant"}]
        stats: dict[str, Any] = {}

        # Act
        await retriever.search("orders", filters, self._provider(docs_v1, calls), stats=stats)
        await retriever.search("orders", filters, self._provider(docs_v2, calls), stats=stats)
        refreshed = await retriever.search("refund", filters, self._provider(docs_v2, calls), stats=stats)

        # Assert
        assert stats["bm25_build_count"] == 2
        assert stats["bm25_reuse_count"] == 1
        assert [item.resource_id for item in refreshed] == ["orders"]

    async def test_merge_dedupes_resource_id_across_filter_groups(self):
        """同一文档命中多个授权组时应去重并保留更高分组得分。"""
        # Arrange
        docs = [
            _doc("a", content="gmv 口径", metadata={"visibility": "tenant", "tenant_id": 1}),
            _doc(
                "b",
                content="gmv 口径 口径",
                metadata={"visibility": "tenant", "tenant_id": 1, "datasource": "demo"},
            ),
            _doc("c", content="gmv 口径", metadata={"datasource": "demo"}),
            _doc("d", content="gmv", metadata={"datasource": "demo"}),
        ]
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        groups = [{"visibility": "tenant", "tenant_id": 1}, {"datasource": "demo"}]
        stats: dict[str, Any] = {}

        # Act
        results = await retriever.search(
            "gmv", groups, self._provider(docs, []), top_k=10, stats=stats,
        )

        # Assert
        # b 在两个组都有命中但只出现一次；a/d 归一化满分同分按 id 升序。
        assert [item.resource_id for item in results] == ["a", "d", "b", "c"]
        assert sum(1 for item in results if item.resource_id == "b") == 1
        assert stats["bm25_build_count"] == 2
        assert stats["bm25_doc_count"] == 8

    async def test_provider_error_propagates_and_recorded_in_stats(self):
        """corpus_provider 异常应向上传播并在 stats 记录 error。"""
        # Arrange
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)

        async def broken_provider(filters: dict[str, Any]) -> list[IndexedDocument]:
            raise RuntimeError("corpus unavailable")

        stats: dict[str, Any] = {}

        # Act / Assert
        with pytest.raises(RuntimeError, match="corpus unavailable"):
            await retriever.search("gmv", [{"visibility": "tenant"}], broken_provider, stats=stats)
        assert stats["bm25_error_count"] == 1
        assert stats["bm25_errors"] == ["group_0:RuntimeError"]

    async def test_lru_eviction_rebuilds_evicted_scope(self):
        """超过 max_scopes 的最旧作用域应被淘汰，再次查询时重建。"""
        # Arrange
        docs = [_doc("d1", content="gmv 指标")]
        retriever = Bm25Retriever(Bm25Config(), max_scopes=1)
        provider = self._provider(docs, [])
        stats: dict[str, Any] = {}

        # Act
        await retriever.search("gmv", [{"visibility": "tenant"}], provider, stats=stats)
        await retriever.search("gmv", [{"visibility": "system"}], provider, stats=stats)
        await retriever.search("gmv", [{"visibility": "tenant"}], provider, stats=stats)

        # Assert
        assert stats["bm25_build_count"] == 3
        assert stats["bm25_reuse_count"] == 0

    async def test_invalidate_scope_forces_rebuild(self):
        """定向失效与全量失效都应触发对应作用域重建。"""
        # Arrange
        docs = [_doc("d1", content="gmv 指标")]
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        provider = self._provider(docs, [])
        filters = [{"visibility": "tenant"}]
        stats: dict[str, Any] = {}

        # Act
        await retriever.search("gmv", filters, provider, stats=stats)
        retriever.invalidate(Bm25Retriever._scope_key(filters[0]))
        await retriever.search("gmv", filters, provider, stats=stats)
        await retriever.search("gmv", filters, provider, stats=stats)
        retriever.invalidate(None)
        await retriever.search("gmv", filters, provider, stats=stats)

        # Assert
        assert stats["bm25_build_count"] == 3
        assert stats["bm25_reuse_count"] == 1
