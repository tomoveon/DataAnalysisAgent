"""精确匹配通道测试。

覆盖功能点：
- 查询词面提取（标识符 run / 点号路径 / 引号词组 / 中文连续片段）；
- exact_keys 大小写归一后的等值匹配（禁止无边界子串）；
- 类型前缀与 match_reason 生成；
- 逐授权过滤组下推（多租户、not: 前缀）与跨组去重；
- 得分规则（完整等值 1.0 / 引号词组 0.9）与 top_k 截断。
"""

from __future__ import annotations

import pytest

from src.knowledge.bm25_retriever import IndexedDocument
from src.knowledge.exact_retriever import ExactMatchConfig, ExactRetriever, extract_query_terms


# 方法作用：构造带 exact_keys 的测试文档工厂。
# Args: doc_id - 稳定资源 ID；keys - exact_keys 列表；metadata - 权限边界（缺省 tenant 可见）。
# Returns: IndexedDocument 实例。
def _doc(
    doc_id: str,
    keys: list[str],
    *,
    resource_type: str = "table",
    metadata: dict | None = None,
) -> IndexedDocument:
    return IndexedDocument(
        doc_id=doc_id,
        resource_type=resource_type,
        title=doc_id,
        content=f"{doc_id} 描述正文",
        metadata={"visibility": "tenant"} if metadata is None else metadata,
        exact_keys=keys,
    )


class TestExactRetriever:
    """覆盖查询词面提取与授权等值匹配（对应 exact_retriever 功能点）。"""

    def test_extract_query_terms_covers_all_word_surface_kinds(self):
        """词面提取应覆盖引号词组、点号路径、标识符 run 与中文窗口。"""
        # Arrange
        query = '统计"已支付订单"的 orders.order_amount 与 customerName GMV 销售净收入'

        # Act
        terms = extract_query_terms(query)
        term_map = dict(terms)

        # Assert
        assert term_map["已支付订单"] == pytest.approx(0.9)
        assert term_map["orders.order_amount"] == pytest.approx(1.0)
        assert term_map["orders"] == pytest.approx(1.0)
        assert term_map["order_amount"] == pytest.approx(1.0)
        assert term_map["customername"] == pytest.approx(1.0)
        assert term_map["gmv"] == pytest.approx(1.0)
        assert term_map["销售净收入"] == pytest.approx(1.0)

    def test_extract_query_terms_handles_chinese_segment_windows(self):
        """中文连续片段应产出全部连续窗口（等值命中才生效）。"""
        # Arrange
        query = "查询销售净收入口径"

        # Act
        terms = extract_query_terms(query)

        # Assert
        assert any(
            term == "销售净收入" and score == pytest.approx(1.0) for term, score in terms
        )
        # 词面数量有上限保护，超长查询不会爆炸。
        long_query = "测" * 200
        assert len(extract_query_terms(long_query)) <= 64

    async def test_exact_table_name_metric_code_and_prefix_reasons(self):
        """类型前缀应决定 match_reason：表名与指标编码分别命中。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [
            _doc("tbl-orders", ["table:orders"]),
            _doc("metric-gmv", ["metric:gmv"], resource_type="metric"),
            _doc("abbrev-roi", ["abbrev:ROI"], resource_type="metric"),
        ]

        # Act
        results = await retriever.search(
            "orders GMV ROI", entries, [{"visibility": "tenant"}],
        )

        # Assert
        assert len(results) == 3
        reasons = {item.resource_id: item.match_reasons for item in results}
        assert reasons["tbl-orders"] == ["exact:table_name:orders"]
        assert reasons["metric-gmv"] == ["exact:metric_code:gmv"]
        assert reasons["abbrev-roi"] == ["exact:abbreviation:roi"]
        assert results[0].channel_ranks == {"exact": 1}
        assert results[0].channel_scores == {"exact": 1.0}

    async def test_no_unbounded_substring_matching(self):
        """等值匹配必须有边界：id 不能命中 user_id，反之 user_id 命中自身。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [_doc("col-user-id", ["user_id"], resource_type="column")]

        # Act
        short = await retriever.search("id", entries, [{"visibility": "tenant"}])
        exact = await retriever.search("user_id", entries, [{"visibility": "tenant"}])

        # Assert
        assert short == []
        assert [item.resource_id for item in exact] == ["col-user-id"]
        assert exact[0].match_reasons == ["exact:alias:user_id"]

    async def test_dotted_path_matches_table_column_and_segments(self):
        """点号路径应同时命中 table.column 整体与各段独立条目。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [
            _doc("tbl", ["table:orders"]),
            _doc("col", ["column:order_amount"], resource_type="column"),
            _doc("path", ["column:orders.order_amount"], resource_type="column"),
        ]

        # Act
        results = await retriever.search(
            "orders.order_amount", entries, [{"visibility": "tenant"}],
        )

        # Assert
        assert {item.resource_id for item in results} == {"tbl", "col", "path"}
        path_item = next(item for item in results if item.resource_id == "path")
        assert path_item.match_reasons == ["exact:column_name:orders.order_amount"]
        # 全部完整等值 1.0，同分按 resource_id 升序稳定排序。
        assert [item.resource_id for item in results] == ["col", "path", "tbl"]
        assert [item.channel_ranks["exact"] for item in results] == [1, 2, 3]

    async def test_case_insensitive_camel_case_and_chinese_enum(self):
        """camelCase 大小写归一命中，中文枚举词面完整等值命中。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [
            _doc("col-cn", ["column:customerName"], resource_type="column"),
            _doc("enum-paid", ["enum:已支付订单"], resource_type="enum"),
            _doc("alias-rev", ["销售净收入"]),
        ]

        # Act
        results = await retriever.search(
            "customerName 已支付订单 销售净收入", entries, [{"visibility": "tenant"}],
        )

        # Assert
        reasons = {item.resource_id: item.match_reasons for item in results}
        assert reasons["col-cn"] == ["exact:column_name:customername"]
        assert reasons["enum-paid"] == ["exact:enum:已支付订单"]
        assert reasons["alias-rev"] == ["exact:alias:销售净收入"]

    async def test_quoted_phrase_scores_lower_than_full_equality(self):
        """引号词组得分 0.9，低于完整等值 1.0，并影响排序。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [
            _doc("quoted", ["已支付订单"]),
            _doc("full", ["销售净收入"]),
        ]

        # Act
        results = await retriever.search(
            '统计"已支付订单"的销售净收入', entries, [{"visibility": "tenant"}],
        )

        # Assert
        assert [item.resource_id for item in results] == ["full", "quoted"]
        assert results[0].channel_scores["exact"] == pytest.approx(1.0)
        assert results[1].channel_scores["exact"] == pytest.approx(0.9)

    async def test_tenant_isolation_and_not_prefix_filters(self):
        """每个授权组单独过滤：租户隔离与 not: 前缀都必须生效。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [
            _doc("t1", ["orders"], metadata={"visibility": "tenant", "tenant_id": 1}),
            _doc("t2", ["orders"], metadata={"visibility": "tenant", "tenant_id": 2}),
            _doc("s1", ["orders"], metadata={"visibility": "system"}),
        ]

        # Act
        tenant1 = await retriever.search(
            "orders", entries, [{"visibility": "tenant", "tenant_id": 1}],
        )
        not_system = await retriever.search(
            "orders", entries, [{"visibility": "not:system"}],
        )

        # Assert
        assert [item.resource_id for item in tenant1] == ["t1"]
        assert tenant1[0].tenant_id == 1
        assert [item.resource_id for item in not_system] == ["t1", "t2"]

    async def test_cross_group_dedup_keeps_single_candidate(self):
        """同一文档命中多个授权组时应去重为单条并保留原因。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [
            _doc(
                "shared",
                ["orders"],
                metadata={"visibility": "tenant", "tenant_id": 1, "datasource": "demo"},
            ),
            _doc("other", ["users"], metadata={"datasource": "demo"}),
        ]
        groups = [{"visibility": "tenant", "tenant_id": 1}, {"datasource": "demo"}]

        # Act
        results = await retriever.search("orders users", entries, groups)

        # Assert
        # 同分按 resource_id 升序：other 先于 shared；shared 跨组只出现一次。
        assert [item.resource_id for item in results] == ["other", "shared"]
        assert results[1].match_reasons == ["exact:alias:orders"]
        assert results[1].channel_ranks == {"exact": 2}
        assert results[0].channel_ranks == {"exact": 1}

    async def test_empty_query_and_no_match_return_empty(self):
        """空查询与无词面命中都应返回空列表。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [_doc("d1", ["orders"])]

        # Act / Assert
        assert await retriever.search("", entries, [{"visibility": "tenant"}]) == []
        assert await retriever.search("完全无关的中文问题", entries, [{"visibility": "tenant"}]) == []
        assert await retriever.search("orders", [], [{"visibility": "tenant"}]) == []

    async def test_top_k_truncation_keeps_score_order(self):
        """结果应按得分降序、同分 resource_id 升序截断到 top_k。"""
        # Arrange
        retriever = ExactRetriever(ExactMatchConfig())
        entries = [
            _doc(f"t{index}", ["table:orders"]) for index in range(6)
        ]

        # Act
        results = await retriever.search(
            "orders", entries, [{"visibility": "tenant"}], top_k=3,
        )

        # Assert
        assert [item.resource_id for item in results] == ["t0", "t1", "t2"]
        assert [item.channel_ranks["exact"] for item in results] == [1, 2, 3]
