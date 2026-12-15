"""RRF 融合与类型配额归并测试。

覆盖功能点：
- RRF 公式精确值（手算验证）与通道权重差异；
- resource_id 去重合并（通道排名/得分/原因合并、metadata 并集、信息最全基底）；
- 同分按 resource_id 升序的稳定排序与 top_k 截断；
- apply_type_quota 分组限额、至少 1 条保底、未覆盖类型剩余名额与轮转归并。
"""

from __future__ import annotations

import pytest

from src.knowledge.rank_fusion import apply_type_quota, rrf_fuse
from src.knowledge.retrieval_contracts import RetrievalCandidate, RrfFusionConfig


# 方法作用：构造测试候选的便捷工厂。
# Args: resource_id - 稳定资源 ID；resource_type - 资源类型；rrf - 融合得分；kwargs - 其余字段。
# Returns: RetrievalCandidate 实例。
def _cand(
    resource_id: str,
    resource_type: str,
    rrf: float,
    **kwargs,
) -> RetrievalCandidate:
    return RetrievalCandidate(
        resource_id=resource_id,
        resource_type=resource_type,  # type: ignore[arg-type]
        rrf_score=rrf,
        **kwargs,
    )


class TestRankFusion:
    """覆盖 RRF 融合与异构类型配额（对应 rank_fusion 功能点）。"""

    def test_rrf_formula_exact_values(self):
        """RRF 得分应精确等于 Σ w/(k+rank)，未出现通道贡献 0。"""
        # Arrange
        config = RrfFusionConfig(k=60, weights={"dense": 1.0, "bm25": 1.0})
        dense = [_cand("a", "table", 0.0), _cand("b", "table", 0.0)]
        bm25 = [_cand("a", "table", 0.0), _cand("c", "knowledge", 0.0)]

        # Act
        fused = rrf_fuse({"dense": dense, "bm25": bm25}, config)

        # Assert
        scores = {item.resource_id: item.rrf_score for item in fused}
        # a 在两通道都是 rank1：1/61 + 1/61。
        assert scores["a"] == pytest.approx(2 / 61)
        # c 仅 bm25 rank2：1/62；b 仅 dense rank2：1/62。
        assert scores["c"] == pytest.approx(1 / 62)
        assert scores["b"] == pytest.approx(1 / 62)
        # b/c 同分，按 resource_id 升序稳定排序。
        assert [item.resource_id for item in fused] == ["a", "b", "c"]
        assert fused[0].channel_ranks == {"dense": 1, "bm25": 1}

    def test_channel_weight_differences_change_ordering(self):
        """通道权重应线性进入 RRF：更高权重通道的候选排在前面。"""
        # Arrange
        config = RrfFusionConfig(k=60, weights={"bm25": 2.0, "dense": 1.0})
        ranked = {
            "dense": [_cand("dense_only", "knowledge", 0.0)],
            "bm25": [_cand("bm25_only", "knowledge", 0.0)],
        }

        # Act
        fused = rrf_fuse(ranked, config)

        # Assert
        assert [item.resource_id for item in fused] == ["bm25_only", "dense_only"]
        assert fused[0].rrf_score == pytest.approx(2.0 / 61)
        assert fused[1].rrf_score == pytest.approx(1.0 / 61)

    def test_exact_channel_default_weight_applied(self):
        """默认权重表应生效：exact 通道 1.2 倍权重。"""
        # Arrange
        config = RrfFusionConfig(k=60)
        ranked = {"exact": [_cand("e1", "metric", 0.0)]}

        # Act
        fused = rrf_fuse(ranked, config)

        # Assert
        assert fused[0].rrf_score == pytest.approx(1.2 / 61)

    def test_dedup_merges_channels_metadata_and_keeps_most_complete_base(self):
        """同 resource_id 应合并通道排名/得分/原因与 metadata 并集。"""
        # Arrange
        config = RrfFusionConfig(k=60, weights={"dense": 1.0, "bm25": 1.0})
        q_dense = _cand(
            "q", "table", 0.0, title="q-dense",
            metadata={"tenant": 1}, channel_ranks={"dense": 2}, channel_scores={"dense": 0.4},
        )
        q_bm25 = _cand(
            "q", "table", 0.0, title="q-bm25",
            metadata={"datasource": "demo"},
            match_reasons=["exact:table_name:q"],
            channel_ranks={"bm25": 1}, channel_scores={"bm25": 1.0},
        )
        p_dense = _cand(
            "p", "knowledge", 0.0, metadata={"source": "dense_only"},
            channel_ranks={"dense": 1}, channel_scores={"dense": 0.9},
        )
        p_bm25 = _cand("p", "knowledge", 0.0)

        # Act
        fused = rrf_fuse({"dense": [q_dense, p_dense], "bm25": [q_bm25, p_bm25]}, config)
        by_id = {item.resource_id: item for item in fused}

        # Assert
        # q 两通道都是 rank1：2/61；p 两通道都是 rank2：2/62，q 排在前。
        assert [item.resource_id for item in fused] == ["q", "p"]
        assert by_id["q"].channel_ranks == {"dense": 1, "bm25": 1}
        assert by_id["q"].rrf_score == pytest.approx(2 / 61)
        assert by_id["q"].channel_scores == {"dense": pytest.approx(0.4), "bm25": pytest.approx(1.0)}
        assert by_id["q"].match_reasons == ["exact:table_name:q"]
        # 信息最全（带 match_reasons）的 bm25 候选作为基底。
        assert by_id["q"].title == "q-bm25"
        assert by_id["q"].metadata == {"datasource": "demo", "tenant": 1}
        # p 的基底来自先出现的 dense 候选，bm25 侧补齐排名。
        assert by_id["p"].metadata == {"source": "dense_only"}
        assert by_id["p"].channel_ranks == {"dense": 2, "bm25": 2}

    def test_tie_breaks_are_deterministic_by_resource_id(self):
        """同分候选必须按 resource_id 升序，与通道遍历顺序无关。"""
        # Arrange
        config = RrfFusionConfig(k=60, weights={"dense": 1.0, "bm25": 1.0})
        ranked = {
            "dense": [_cand("b", "table", 0.0)],
            "bm25": [_cand("a", "table", 0.0)],
        }

        # Act
        fused = rrf_fuse(ranked, config)

        # Assert
        assert [item.resource_id for item in fused] == ["a", "b"]
        assert fused[0].rrf_score == pytest.approx(fused[1].rrf_score)

    def test_top_k_truncation_and_empty_input(self):
        """融合结果应截断到 config.top_k；空输入返回空列表。"""
        # Arrange
        config = RrfFusionConfig(k=60, top_k=2)
        ranked = {
            "dense": [_cand(f"d{index}", "table", 0.0) for index in range(5)],
        }

        # Act
        fused = rrf_fuse(ranked, config)
        empty = rrf_fuse({"dense": []}, config)

        # Assert
        assert [item.resource_id for item in fused] == ["d0", "d1"]
        assert empty == []

    def test_type_quota_caps_and_round_robin_merge(self):
        """配额类型按 round(top_k×占比) 限额，类型间按首次出现轮转归并。"""
        # Arrange
        candidates = (
            [_cand(f"t{index}", "table", 0.60 - index * 0.01) for index in range(6)]
            + [_cand(f"k{index}", "knowledge", 0.50 - index * 0.01) for index in range(6)]
            + [_cand("m0", "metric", 0.20), _cand("m1", "metric", 0.19)]
        )
        quota = {"table": 0.4, "knowledge": 0.4}

        # Act
        result = apply_type_quota(candidates, quota, top_k=10)

        # Assert
        # table/knowledge 各限 4 条，metric 未覆盖类型参与剩余名额竞争。
        assert [item.resource_id for item in result] == [
            "t0", "k0", "m0", "t1", "k1", "m1", "t2", "k2", "t3", "k3",
        ]
        assert len(result) == 10

    def test_type_quota_guarantees_at_least_one_per_quota_type(self):
        """配额覆盖的类型即使占比很低也应至少保留 1 条。"""
        # Arrange
        candidates = [
            _cand("f0", "few_shot", 0.30),
            _cand("f1", "few_shot", 0.20),
            _cand("f2", "few_shot", 0.10),
        ]
        quota = {"few_shot": 0.05}

        # Act
        result = apply_type_quota(candidates, quota, top_k=10)

        # Assert
        # round(10×0.05)=0 → 保底 1 条，取 rrf 最高的 few_shot。
        assert [item.resource_id for item in result] == ["f0"]

    def test_type_quota_uncovered_types_fill_remaining_slots(self):
        """quota 未覆盖的类型按剩余名额竞争，类型内部保持 rrf 排序。"""
        # Arrange
        candidates = (
            [_cand("t0", "table", 0.9), _cand("t1", "table", 0.8)]
            + [_cand(f"k{index}", "knowledge", 0.5 - index * 0.05) for index in range(5)]
        )
        quota = {"table": 0.5}

        # Act
        result = apply_type_quota(candidates, quota, top_k=4)

        # Assert
        # table 限 2 条，knowledge 未覆盖：轮转归并 t0,k0,t1,k1。
        assert [item.resource_id for item in result] == ["t0", "k0", "t1", "k1"]

    def test_type_quota_sorts_input_and_handles_boundaries(self):
        """输入未排序时应内部按 rrf 排序兜底；空输入与 top_k=0 返回空。"""
        # Arrange
        shuffled = [
            _cand("k1", "knowledge", 0.5),
            _cand("t1", "table", 0.9),
            _cand("k0", "knowledge", 0.6),
            _cand("t0", "table", 0.95),
        ]

        # Act
        result = apply_type_quota(shuffled, {}, top_k=3)
        empty = apply_type_quota([], {"table": 0.4}, top_k=5)
        zero = apply_type_quota(shuffled, {}, top_k=0)

        # Assert
        assert [item.resource_id for item in result] == ["t0", "k0", "t1"]
        assert empty == []
        assert zero == []
