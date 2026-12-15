"""BM25 语料指纹失效与索引重建回归测试（原始缺陷复现）。

原始缺陷：语料指纹 = sha256(sorted(doc_id + "|" + document_version))，而
SchemaManager._schema_corpus_docs 生成的 Schema 文档 metadata 无
document_version → 指纹只由 doc_id 决定 → 表名不变、字段改名后 BM25 索引
不重建，继续命中旧字段、漏掉新字段。

修复后：指纹为内容感知 sha256(sorted(doc_id|document_version|content_hash))，
content_hash 覆盖每个文档参与索引的全部文本（title + content + fields 文本 +
exact_keys）；k1/b/max_docs 配置变化同样触发重建；并发重建在新索引对象上
完成后原子切换；重建失败保留旧索引（现有故障语义：异常向上传播）。

断言口径说明：共享分词器会把 snake_case 拆出子词（order_amount → order +
amount），因此「旧字段不再命中」在 BM25 词面层只对无共享子词的改名成立；
对 amount → order_amount 这类共享子词的改名，以「完整词面进入 BM25 命中
原因（match_reasons）」为索引已重建的判据——旧索引不含完整词面 token。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.datasource.schema_snapshot import ColumnInfo, SchemaSnapshot, TableSchema
from src.knowledge.bm25_retriever import (
    Bm25Config,
    Bm25Retriever,
    IndexedDocument,
    IndexedField,
)


# 可切换语料的 fake corpus_provider：记录调用次数，返回当前语料集。
# 每次调用主动让出事件循环，暴露并发交错窗口。
class _SwitchableCorpus:
    """可切换/可注错的语料供给替身。"""

    def __init__(self, docs: list[IndexedDocument]) -> None:
        self.docs = docs
        self.calls = 0
        self.fail = False

    async def __call__(self, filters: dict[str, Any]) -> list[IndexedDocument]:
        self.calls += 1
        await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("corpus down")
        return list(self.docs)


class TestBm25CorpusInvalidation:
    """覆盖内容感知指纹失效、配置重建、并发竞态与失败回退。"""

    @staticmethod
    def _orders_doc(column_text: str) -> IndexedDocument:
        """构造同 doc_id 的 orders 表语料文档（metadata 无 document_version）。"""
        return IndexedDocument(
            doc_id="table:ds.orders",
            resource_type="table",
            title="orders",
            content="",
            metadata={"visibility": "tenant", "tenant_id": 1},
            fields=[
                IndexedField(name="table_name", text="orders", weight=3.0),
                IndexedField(name="column_name", text=column_text, weight=2.5),
            ],
            exact_keys=[],
        )

    async def test_field_rename_triggers_rebuild_and_hits_new_full_token(self):
        """复现原始缺陷：同 doc_id 且无 document_version，字段改名后索引必须重建。

        修复前指纹只由 doc_id 决定 → 复用旧索引，完整词面 order_amount 永远
        不进命中原因；修复后内容哈希变化触发重建。
        """
        # Arrange
        provider = _SwitchableCorpus([self._orders_doc("id amount")])
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act：v1 语料，order_amount 只能通过子词 amount 命中。
        first = await retriever.search("order_amount", filters, provider, top_k=5, stats=stats)

        # Assert：v1 命中原因只有旧字段子词，不含完整词面。
        assert [item.resource_id for item in first] == ["table:ds.orders"]
        assert "amount" in first[0].match_reasons
        assert "order_amount" not in first[0].match_reasons

        # Act：切换到字段改名后的语料（同 doc_id、metadata 不变）。
        provider.docs = [self._orders_doc("id order_amount")]
        builds_before = stats["bm25_build_count"]
        second = await retriever.search("order_amount", filters, provider, top_k=5, stats=stats)

        # Assert：内容变化触发重建，完整词面进入命中原因（旧索引缺失该 token）。
        assert stats["bm25_build_count"] == builds_before + 1
        assert [item.resource_id for item in second] == ["table:ds.orders"]
        assert "order_amount" in second[0].match_reasons

    async def test_disjoint_rename_old_field_no_longer_hits(self):
        """无共享子词的字段改名：新字段命中、旧字段彻底不再命中。"""
        # Arrange
        provider = _SwitchableCorpus([self._orders_doc("id amount")])
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act / Assert：v1 旧字段命中。
        first = await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        assert [item.resource_id for item in first] == ["table:ds.orders"]

        # Act：改为无共享子词的新字段。
        provider.docs = [self._orders_doc("id pay_total")]

        # Assert：新字段命中，旧字段不再命中（修复前旧索引复用会继续命中 amount）。
        hits_new = await retriever.search("pay_total", filters, provider, top_k=5, stats=stats)
        assert [item.resource_id for item in hits_new] == ["table:ds.orders"]
        misses_old = await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        assert misses_old == []

    async def test_unchanged_corpus_reuses_index_without_rebuild(self):
        """内容不变时连续检索只构建一次索引：版本号不变、build 计数不增。"""
        # Arrange
        docs = [self._orders_doc("id amount")]
        provider = _SwitchableCorpus(docs)
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act
        await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        cached_before = retriever._cache[Bm25Retriever._scope_key(filters[0])]
        version_before = cached_before.index.version
        await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        cached_after = retriever._cache[Bm25Retriever._scope_key(filters[0])]

        # Assert
        assert stats["bm25_build_count"] == 1
        assert stats["bm25_reuse_count"] == 1
        assert cached_after.index is cached_before.index
        assert cached_after.index.version == version_before
        assert provider.calls == 2  # provider 每次检索都调用（指纹正确性优先）

    async def test_config_change_rebuilds_index(self):
        """k1 变化后索引重建；配置不再变化时恢复复用。"""
        # Arrange
        config = Bm25Config(k1=1.5, b=0.75)
        provider = _SwitchableCorpus([self._orders_doc("id amount")])
        retriever = Bm25Retriever(config, max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act / Assert：初建。
        await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        assert stats["bm25_build_count"] == 1

        # Act：原地修改配置（k1 变化）→ 指纹不变也必须重建。
        config.k1 = 2.0
        await retriever.search("amount", filters, provider, top_k=5, stats=stats)

        # Assert
        assert stats["bm25_build_count"] == 2
        assert stats["bm25_reuse_count"] == 0

        # Act / Assert：配置稳定后恢复复用。
        await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        assert stats["bm25_build_count"] == 2
        assert stats["bm25_reuse_count"] == 1

    async def test_concurrent_rebuild_is_consistent_without_error(self):
        """两个并发检索同时遇到指纹变化：无异常、结果一致、缓存收敛为完整条目。"""
        # Arrange
        provider = _SwitchableCorpus([self._orders_doc("id amount")])
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}
        await retriever.search("order_amount", filters, provider, top_k=5, stats=stats)

        # Act：切换语料后两个并发检索同时触发重建（provider 内部让出事件循环）。
        provider.docs = [self._orders_doc("id order_amount")]
        results = await asyncio.gather(
            retriever.search("order_amount", filters, provider, top_k=5, stats=stats),
            retriever.search("order_amount", filters, provider, top_k=5, stats=stats),
        )

        # Assert：无异常且两路结果一致，均命中新字段完整词面。
        assert stats["bm25_error_count"] == 0
        for candidates in results:
            assert [item.resource_id for item in candidates] == ["table:ds.orders"]
            assert "order_amount" in candidates[0].match_reasons

        # Assert：缓存最终收敛——第三次检索命中缓存且结果一致。
        third = await retriever.search("order_amount", filters, provider, top_k=5, stats=stats)
        assert [item.resource_id for item in third] == ["table:ds.orders"]
        assert stats["bm25_reuse_count"] >= 1

    async def test_provider_failure_keeps_old_index_serving(self):
        """corpus_provider 抛错时按现有故障语义传播明确错误，旧索引保留可用。"""
        # Arrange
        provider = _SwitchableCorpus([self._orders_doc("id amount")])
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}
        await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        builds_before = stats["bm25_build_count"]

        # Act：切换为抛错语料 → 检索必须抛明确错误，不返回空/半新数据。
        provider.fail = True
        with pytest.raises(RuntimeError, match="corpus down"):
            await retriever.search("amount", filters, provider, top_k=5, stats=stats)

        # Assert：失败后旧索引未被破坏，恢复语料后继续命中旧结果（复用不重建）。
        provider.fail = False
        recovered = await retriever.search("amount", filters, provider, top_k=5, stats=stats)
        assert [item.resource_id for item in recovered] == ["table:ds.orders"]
        assert stats["bm25_build_count"] == builds_before
        assert stats["bm25_reuse_count"] == 1

    async def test_schema_column_rename_visible_through_hybrid_retrieval(self):
        """真实业务链路（SchemaManager._schema_corpus_docs）：字段改名后混合检索可见。

        v1/v2 快照表名不变、快照无版本字段（document_version 为空串）——
        修复前指纹不变导致 BM25 复用旧索引；修复后内容哈希差异触发重建。
        """
        # Arrange：SchemaManager 真实语料构建链路。
        from src.knowledge.hybrid_retriever import HybridCorpus, HybridRetriever
        from src.knowledge.retrieval_contracts import RetrievalQuery
        from src.knowledge.schema_manager import SchemaManager

        docs_builder = SchemaManager._schema_corpus_docs
        snapshot_v1 = SchemaSnapshot([
            TableSchema(
                "orders",
                description="订单表",
                columns=[ColumnInfo("id", "INT"), ColumnInfo("amount", "DECIMAL", comment="订单金额")],
            )
        ])
        snapshot_v2 = SchemaSnapshot([
            TableSchema(
                "orders",
                description="订单表",
                columns=[ColumnInfo("id", "INT"), ColumnInfo("order_amount", "DECIMAL", comment="订单金额")],
            )
        ])
        docs_v1 = docs_builder(snapshot_v1.tables, "ds", 1)
        docs_v2 = docs_builder(snapshot_v2.tables, "ds", 1)

        # Assert：同 doc_id、无版本，但内容哈希使指纹必然不同。
        assert docs_v1[0].doc_id == docs_v2[0].doc_id == "table:ds.orders"
        assert docs_v1[0].metadata["document_version"] == ""
        assert Bm25Retriever._corpus_fingerprint(docs_v1) != Bm25Retriever._corpus_fingerprint(docs_v2)

        provider = _SwitchableCorpus(list(docs_v1))
        from src.knowledge.retrieval_contracts import RetrievalConfig

        retriever = HybridRetriever(RetrievalConfig(mode="hybrid_rrf"))
        corpus = HybridCorpus(corpus_provider=provider)
        filter_groups = [
            {"category": "table", "datasource": "ds", "visibility": "tenant", "tenant_id": 1}
        ]

        # Act / Assert v1：amount 命中（BM25 + Exact 双通道）。
        query_v1 = RetrievalQuery(query="amount", filter_groups=filter_groups, mode="hybrid_rrf", top_k=5)
        result_v1 = await retriever.retrieve(query_v1, corpus)
        orders_v1 = next(item for item in result_v1.candidates if item.resource_id == "table:ds.orders")
        assert "amount" in orders_v1.match_reasons
        assert "exact" in orders_v1.channel_ranks

        # Act：切换 v2 快照语料（表名不变，amount → order_amount）。
        provider.docs = list(docs_v2)

        # Assert v2：order_amount 完整词面进入 BM25 命中原因
        # （修复前旧索引缺失该 token，此断言失败即原始缺陷复现）。
        query_v2 = RetrievalQuery(query="order_amount", filter_groups=filter_groups, mode="hybrid_rrf", top_k=5)
        result_v2 = await retriever.retrieve(query_v2, corpus)
        orders_v2 = next(item for item in result_v2.candidates if item.resource_id == "table:ds.orders")
        assert "order_amount" in orders_v2.match_reasons

        # Assert v2：旧字段不再被 Exact 通道命中（等值键 column:amount 已不存在）。
        query_old = RetrievalQuery(query="amount", filter_groups=filter_groups, mode="hybrid_rrf", top_k=5)
        result_old = await retriever.retrieve(query_old, corpus)
        orders_old = next(item for item in result_old.candidates if item.resource_id == "table:ds.orders")
        assert "exact" not in orders_old.channel_ranks


class TestBm25InvalidationGaps:
    """补缺验收（spec/62 §4.1）：注释/描述变化、字段增删、文档正文更新、
    权限迁移与跨过滤组语料隔离的失效行为。"""

    # 方法作用：用真实 SchemaManager 语料构建器构造单表语料文档。
    # Args: description - 表描述；columns - (列名, 注释) 列表。
    # Returns: IndexedDocument 列表。
    @staticmethod
    def _schema_docs(
        description: str = "订单表",
        columns: list[tuple[str, str]] | None = None,
    ) -> list:
        from src.knowledge.schema_manager import SchemaManager

        cols = [
            ColumnInfo(name, "DECIMAL", comment=comment)
            for name, comment in (columns or [("id", ""), ("amount", "订单金额")])
        ]
        snapshot = SchemaSnapshot([TableSchema("orders", description=description, columns=cols)])
        return SchemaManager._schema_corpus_docs(snapshot.tables, "ds", 1)

    # 验证字段注释变化（同表同列名）触发索引重建，新注释词面可命中。
    # Args: 无。
    # Returns: 无。
    async def test_column_comment_change_triggers_rebuild(self):
        # Arrange：v1 注释「订单金额」，v2 注释「订单实付金额」（表名/列名不变）。
        docs_v1 = self._schema_docs(columns=[("id", ""), ("amount", "订单金额")])
        docs_v2 = self._schema_docs(columns=[("id", ""), ("amount", "订单实付金额")])
        assert docs_v1[0].doc_id == docs_v2[0].doc_id == "table:ds.orders"
        assert Bm25Retriever._corpus_fingerprint(docs_v1) != Bm25Retriever._corpus_fingerprint(docs_v2)

        provider = _SwitchableCorpus(list(docs_v1))
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act / Assert v1：旧注释语料中「实付」词面不命中（首次检索建立 v1 索引）。
        assert await retriever.search("实付", filters, provider, top_k=5, stats=stats) == []
        builds_before = stats["bm25_build_count"]
        assert builds_before == 1

        # Act：切换注释变化后的语料。
        provider.docs = list(docs_v2)
        hits = await retriever.search("实付", filters, provider, top_k=5, stats=stats)

        # Assert：注释变化触发重建，新注释词面进入命中原因。
        assert stats["bm25_build_count"] == builds_before + 1
        assert [item.resource_id for item in hits] == ["table:ds.orders"]
        assert "实付" in hits[0].match_reasons

    # 验证表描述变化（同表名）触发索引重建，新描述词面可命中。
    # Args: 无。
    # Returns: 无。
    async def test_table_description_change_triggers_rebuild(self):
        # Arrange：v1 描述「订单表」，v2 描述「退款订单表」。
        docs_v1 = self._schema_docs(description="订单表")
        docs_v2 = self._schema_docs(description="退款订单表")
        assert Bm25Retriever._corpus_fingerprint(docs_v1) != Bm25Retriever._corpus_fingerprint(docs_v2)

        provider = _SwitchableCorpus(list(docs_v1))
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act / Assert v1：「退款」不命中（首次检索建立 v1 索引）。
        assert await retriever.search("退款", filters, provider, top_k=5, stats=stats) == []
        builds_before = stats["bm25_build_count"]

        # Act：切换描述变化后的语料。
        provider.docs = list(docs_v2)
        hits = await retriever.search("退款", filters, provider, top_k=5, stats=stats)

        # Assert：描述变化触发重建且新词面命中。
        assert stats["bm25_build_count"] == builds_before + 1
        assert [item.resource_id for item in hits] == ["table:ds.orders"]
        assert "退款" in hits[0].match_reasons

    # 验证字段新增触发重建（新字段完整词面可命中），字段删除后旧字段不再命中。
    # Args: 无。
    # Returns: 无。
    async def test_column_add_and_drop_trigger_rebuild(self):
        # Arrange
        docs_v1 = self._schema_docs(columns=[("id", ""), ("amount", "")])
        docs_v2 = self._schema_docs(columns=[("id", ""), ("amount", ""), ("discount_fee", "")])
        docs_v3 = self._schema_docs(columns=[("id", "")])
        provider = _SwitchableCorpus(list(docs_v1))
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act / Assert v1：新字段 discount_fee 不命中（首次检索建立 v1 索引）。
        assert await retriever.search("discount_fee", filters, provider, top_k=5, stats=stats) == []
        builds_before = stats["bm25_build_count"]

        # Act：新增字段后检索。
        provider.docs = list(docs_v2)
        added = await retriever.search("discount_fee", filters, provider, top_k=5, stats=stats)

        # Assert：新增字段触发重建，完整词面进入命中原因。
        assert stats["bm25_build_count"] == builds_before + 1
        assert [item.resource_id for item in added] == ["table:ds.orders"]
        assert "discount_fee" in added[0].match_reasons

        # Act：删除 amount 字段后检索旧字段。
        builds_before = stats["bm25_build_count"]
        provider.docs = list(docs_v3)
        dropped = await retriever.search("amount", filters, provider, top_k=5, stats=stats)

        # Assert：字段删除触发重建，旧字段彻底不再命中。
        assert stats["bm25_build_count"] == builds_before + 1
        assert dropped == []

    # 验证知识条目正文更新（同 doc_id、metadata 不变、无版本号）触发索引重建。
    # Args: 无。
    # Returns: 无。
    async def test_document_content_update_same_doc_id_triggers_rebuild(self):
        # Arrange：同 doc_id 的知识条目，正文 v1 → v2。
        def rule_doc(content_text: str) -> IndexedDocument:
            return IndexedDocument(
                doc_id="kb-rule:1",
                resource_type="knowledge",
                title="退款口径",
                content=content_text,
                metadata={"visibility": "tenant", "tenant_id": 1, "category": "business_rule"},
                fields=[IndexedField(name="content", text=content_text, weight=1.0)],
                exact_keys=["alias:退款"],
            )

        docs_v1 = [rule_doc("退款订单不计入销售额")]
        docs_v2 = [rule_doc("退款订单不计入GMV，仅统计实付金额")]
        assert docs_v1[0].doc_id == docs_v2[0].doc_id
        assert Bm25Retriever._corpus_fingerprint(docs_v1) != Bm25Retriever._corpus_fingerprint(docs_v2)

        provider = _SwitchableCorpus(list(docs_v1))
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        filters = [{"visibility": "tenant", "tenant_id": 1}]
        stats: dict[str, Any] = {}

        # Act / Assert v1：旧正文只有「退款」词面命中，「实付」不命中。
        hits_refund = await retriever.search("退款", filters, provider, top_k=5, stats=stats)
        assert [item.resource_id for item in hits_refund] == ["kb-rule:1"]
        assert await retriever.search("实付", filters, provider, top_k=5, stats=stats) == []
        builds_before = stats["bm25_build_count"]

        # Act：正文更新后检索新词面。
        provider.docs = list(docs_v2)
        hits_updated = await retriever.search("实付", filters, provider, top_k=5, stats=stats)

        # Assert：正文变化触发重建，新词面命中。
        assert stats["bm25_build_count"] == builds_before + 1
        assert [item.resource_id for item in hits_updated] == ["kb-rule:1"]
        assert "实付" in hits_updated[0].match_reasons

    # 验证权限迁移（同 doc_id 语料在租户间转移）后旧租户过滤组不再命中、
    # 新租户命中且候选携带新租户元数据——旧索引不串权。
    # Args: 无。
    # Returns: 无。
    async def test_permission_rescope_moves_doc_between_tenant_scopes(self):
        # Arrange：按过滤组归属返回语料的 provider，owned_by 控制条目当前归属租户。
        class _RescopeCorpus:
            def __init__(self) -> None:
                self.owned_by = 1
                self.calls: list[int] = []

            async def __call__(self, filters: dict[str, Any]) -> tuple[IndexedDocument, ...]:
                tenant_id = int((filters or {}).get("tenant_id", 0))
                self.calls.append(tenant_id)
                if tenant_id != self.owned_by:
                    return ()
                return (
                    IndexedDocument(
                        doc_id="table:ds.orders",
                        resource_type="table",
                        title="orders",
                        content="订单表",
                        metadata={
                            "visibility": "tenant",
                            "tenant_id": self.owned_by,
                            "category": "table",
                            "datasource": "ds",
                        },
                        fields=[IndexedField(name="table_name", text="orders", weight=3.0)],
                        exact_keys=["table:orders"],
                    ),
                )

        provider = _RescopeCorpus()
        retriever = Bm25Retriever(Bm25Config(), max_scopes=4)
        group_t1 = [{"visibility": "tenant", "tenant_id": 1}]
        group_t2 = [{"visibility": "tenant", "tenant_id": 2}]
        stats: dict[str, Any] = {}

        # Act：条目归属租户 1。
        hit_t1 = await retriever.search("orders", group_t1, provider, top_k=5, stats=stats)
        miss_t2 = await retriever.search("orders", group_t2, provider, top_k=5, stats=stats)

        # Assert：租户 1 命中，租户 2 空命中。
        assert [item.resource_id for item in hit_t1] == ["table:ds.orders"]
        assert hit_t1[0].tenant_id == 1
        assert miss_t2 == []

        # Act：权限迁移到租户 2（同 doc_id、同内容，metadata.tenant_id 变化）。
        builds_before = stats["bm25_build_count"]
        provider.owned_by = 2
        after_t1 = await retriever.search("orders", group_t1, provider, top_k=5, stats=stats)
        hit_t2 = await retriever.search("orders", group_t2, provider, top_k=5, stats=stats)

        # Assert：旧租户语料清空 → 指纹变化 → 重建为空索引，不再命中（不串权）；
        # 新租户语料从空变为有 → 同样重建并命中，候选 tenant_id 为 2。
        # 两个作用域各重建一次（t1: 1 文档 → 空；t2: 空 → 1 文档）。
        assert after_t1 == []
        assert [item.resource_id for item in hit_t2] == ["table:ds.orders"]
        assert hit_t2[0].tenant_id == 2
        assert stats["bm25_build_count"] == builds_before + 2

        # Assert：两个过滤组是不同作用域键，缓存各自持有独立索引。
        assert Bm25Retriever._scope_key(group_t1[0]) != Bm25Retriever._scope_key(group_t2[0])
        assert len(retriever._cache) == 2

    # 验证 HybridRetriever 层面：BM25 与 Exact 共享语料后，不同租户过滤组的语料
    # 缓存键不同，同 doc_id 的两份语料互不污染（各自召回各自内容与元数据）。
    # Args: 无。
    # Returns: 无。
    async def test_hybrid_same_doc_id_corpus_isolated_per_filter_group(self):
        # Arrange：同 doc_id 在两个租户语料中内容不同，provider 按过滤组返回。
        from src.knowledge.hybrid_retriever import HybridCorpus, HybridRetriever
        from src.knowledge.retrieval_contracts import RetrievalConfig, RetrievalQuery

        provider_calls: list[int] = []

        async def provider(filters: dict[str, Any]) -> tuple[IndexedDocument, ...]:
            tenant_id = int((filters or {}).get("tenant_id", 0))
            provider_calls.append(tenant_id)
            return (
                IndexedDocument(
                    doc_id="kb-shared-doc",
                    resource_type="knowledge",
                    title=f"租户{tenant_id}口径",
                    content=f"租户{tenant_id}专属口径说明",
                    metadata={
                        "visibility": "tenant",
                        "tenant_id": tenant_id,
                        "category": "business_rule",
                    },
                    fields=[IndexedField(name="content", text=f"租户{tenant_id}专属口径说明", weight=1.0)],
                    exact_keys=["alias:专属"],
                ),
            )

        retriever = HybridRetriever(RetrievalConfig(mode="hybrid_rrf"))
        corpus = HybridCorpus(corpus_provider=provider)
        query_t1 = RetrievalQuery(
            query="专属口径",
            filter_groups=[{"visibility": "tenant", "tenant_id": 1}],
            mode="hybrid_rrf",
            top_k=5,
        )
        query_t2 = RetrievalQuery(
            query="专属口径",
            filter_groups=[{"visibility": "tenant", "tenant_id": 2}],
            mode="hybrid_rrf",
            top_k=5,
        )

        # Act：同一检索器、同一语料供给器下先后执行两个租户的查询。
        result_t1 = await retriever.retrieve(query_t1, corpus)
        result_t2 = await retriever.retrieve(query_t2, corpus)

        # Assert 1：每个过滤组各自拉取一次语料（键不同，不合并、不跨组复用）。
        assert provider_calls == [1, 2]
        assert result_t1.trace.embedding_stats["corpus_load_calls"] == 1
        assert result_t2.trace.embedding_stats["corpus_load_calls"] == 1

        # Assert 2：各组候选只携带本组内容与租户元数据，互不串内容。
        for result, tenant_id in ((result_t1, 1), (result_t2, 2)):
            assert result.candidates, "本组语料必须被召回"
            for item in result.candidates:
                assert item.resource_id == "kb-shared-doc"
                assert f"租户{tenant_id}" in item.content
                assert f"租户{3 - tenant_id}" not in item.content
                assert str(item.tenant_id) == str(tenant_id)

        # Assert 3：租户 2 查询不复用租户 1 的索引；租户 1 再次查询命中自己的作用域缓存。
        assert result_t2.trace.embedding_stats["bm25_reuse_count"] == 0
        result_t1_again = await retriever.retrieve(query_t1, corpus)
        assert result_t1_again.trace.embedding_stats["bm25_reuse_count"] == 1
