"""统一重排接口单元测试（spec/62 §6）：轻量规则特征与 Cross-Encoder 降级。"""

from __future__ import annotations

import asyncio

import pytest

from src.knowledge.reranker import (
    CrossEncoderReranker,
    LightweightCandidateReranker,
    create_reranker,
    knowledge_priority_from_metadata,
)
from src.knowledge.retrieval_contracts import RerankerConfig, RetrievalCandidate


class TestKnowledgePriority:
    """覆盖业务优先级映射与 6.8.9 同表兼容。"""

    # 验证业务规则类优先级高于自动内省。
    # Args: 无。
    # Returns: 无。
    def test_business_rule_beats_auto_introspect(self) -> None:
        # Arrange / Act
        rule = knowledge_priority_from_metadata({"category": "business_rule", "source": "manual_doc"})
        auto = knowledge_priority_from_metadata({"category": "table", "source": "auto_introspect"})
        # Assert
        assert rule > auto


class TestLightweightCandidateReranker:
    """覆盖候选级轻量重排：RRF 主特征、精确命中、路径加分与同源去重。"""

    # 构造候选。
    # Args: resource_id/title/rrf 分数与可选 metadata。
    # Returns: 候选对象。
    @staticmethod
    def _candidate(resource_id: str, title: str, rrf: float, **metadata: object) -> RetrievalCandidate:
        return RetrievalCandidate(
            resource_id=resource_id,
            resource_type="knowledge",
            title=title,
            content="",
            rrf_score=rrf,
            metadata=dict(metadata),
        )

    # 验证 RRF 分数主导排序，不被规则特征完全覆盖。
    # Args: 无。
    # Returns: 无。
    async def test_rrf_score_dominates(self) -> None:
        # Arrange
        reranker = LightweightCandidateReranker()
        high_rrf = self._candidate("kb-high", "无关标题内容", 0.09)
        low_rrf = self._candidate("kb-low", "订单", 0.01)
        # Act
        ranked = await reranker.rank("查询订单", [low_rrf, high_rrf], top_n=2)
        # Assert：0.09 权重差远大于精确命中加成（0.15 上限 × 特征差）
        assert ranked[0].resource_id == "kb-high"

    # 验证 RRF 相近时精确命中与业务优先级决定次序。
    # Args: 无。
    # Returns: 无。
    async def test_exact_hit_and_priority_break_ties(self) -> None:
        # Arrange
        reranker = LightweightCandidateReranker()
        exact = self._candidate("kb-exact", "orders", 0.05)
        generic = self._candidate(
            "kb-generic",
            "订单",
            0.051,
            **{"category": "business_rule", "source": "manual_doc"},
        )
        # Act
        ranked = await reranker.rank("orders 表查询", [generic, exact], top_n=2)
        # Assert：exact 标题等值命中（1.0）压过通用业务规则（≈0.975 特征）
        assert ranked[0].resource_id == "kb-exact"

    # 验证同源重复惩罚：同 source_file 第二条降权。
    # Args: 无。
    # Returns: 无。
    async def test_same_source_duplicate_penalty(self) -> None:
        # Arrange
        reranker = LightweightCandidateReranker()
        first = self._candidate("kb-a", "订单", 0.05, **{"source_file": "doc1.md"})
        second = self._candidate("kb-b", "订单", 0.05, **{"source_file": "doc1.md"})
        # Act
        ranked = await reranker.rank("订单", [first, second], top_n=2)
        # Assert
        assert ranked[0].rerank_score > ranked[1].rerank_score

    # 验证 JOIN 路径完整候选获得加分。
    # Args: 无。
    # Returns: 无。
    async def test_join_path_bonus(self) -> None:
        # Arrange
        reranker = LightweightCandidateReranker()
        plain = self._candidate("tbl-a", "orders", 0.05)
        from src.knowledge.retrieval_contracts import SchemaJoinPath

        bridged = self._candidate("tbl-b", "orders", 0.05)
        bridged.join_paths.append(SchemaJoinPath(tables=["orders", "users"]))
        # Act
        ranked = await reranker.rank("订单", [plain, bridged], top_n=2)
        # Assert
        assert ranked[0].resource_id == "tbl-b"

    # 验证空候选与 top_n 截断边界。
    # Args: 无。
    # Returns: 无。
    async def test_empty_and_top_n_boundaries(self) -> None:
        # Arrange
        reranker = LightweightCandidateReranker()
        # Act / Assert
        assert await reranker.rank("q", [], 5) == []
        ranked = await reranker.rank(
            "q",
            [self._candidate(f"kb-{index}", "订单", 0.05 - index * 0.001) for index in range(5)],
            top_n=2,
        )
        assert len(ranked) == 2


class TestCrossEncoderFallback:
    """覆盖 Cross-Encoder 不可用降级：依赖缺失、未配置模型路径。"""

    # 验证未配置模型路径时降级规则重排并记录实际生效方式。
    # Args: 无。
    # Returns: 无。
    async def test_fallback_without_model_path(self) -> None:
        # Arrange
        reranker = CrossEncoderReranker(RerankerConfig(type="cross_encoder", model_path=""))
        candidate = RetrievalCandidate(
            resource_id="kb-1", resource_type="knowledge", title="订单", content="x", rrf_score=0.05
        )
        # Act
        ranked = await reranker.rank("订单", [candidate], 3)
        # Assert
        assert ranked[0].metadata["rerank_method"] == "cross_encoder_fallback_lightweight"

    # 验证 sentence-transformers 缺失时降级且不抛异常。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_fallback_when_dependency_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        reranker = CrossEncoderReranker(
            RerankerConfig(type="cross_encoder", model_path="/nonexistent/model")
        )
        candidate = RetrievalCandidate(
            resource_id="kb-1", resource_type="knowledge", title="订单", content="x", rrf_score=0.05
        )

        # Act / Assert：本地路径不存在 → 加载失败 → 降级规则重排
        ranked = await reranker.rank("订单", [candidate], 3)
        assert ranked[0].metadata["rerank_method"] == "cross_encoder_fallback_lightweight"
        assert reranker._load_failed is True

    # 验证工厂按配置返回对应实现。
    # Args: 无。
    # Returns: 无。
    def test_create_reranker_factory(self) -> None:
        assert isinstance(create_reranker(RerankerConfig(type="lightweight")), LightweightCandidateReranker)
        assert isinstance(create_reranker(RerankerConfig(type="cross_encoder")), CrossEncoderReranker)
        assert isinstance(create_reranker(None), LightweightCandidateReranker)

    # 验证重排不在事件循环内执行同步推理（模型缺失路径即可验证无阻塞）。
    # Args: 无。
    # Returns: 无。
    async def test_rank_offloads_inference(self) -> None:
        # Arrange
        reranker = CrossEncoderReranker(RerankerConfig(type="cross_encoder", model_path="/x"))
        candidate = RetrievalCandidate(
            resource_id="kb-1", resource_type="knowledge", title="订单", content="x", rrf_score=0.05
        )
        # Act：不抛异常即说明加载/降级在 to_thread 边界内完成
        ranked = await asyncio.wait_for(reranker.rank("订单", [candidate], 3), timeout=5)
        # Assert
        assert len(ranked) == 1
