"""知识检索离线评测指标测试。"""

from __future__ import annotations

import math

import pytest

from src.knowledge.retrieval_eval import (
    HybridRetrievalReport,
    compute_latency_percentiles,
    evaluate_column_recall,
    evaluate_few_shot_hit_rate,
    evaluate_hybrid_cases,
    evaluate_join_path_coverage,
    evaluate_retrieval_cases,
    evaluate_table_recall,
    ndcg_at_k,
)


class TestRetrievalEvaluation:
    """覆盖 Recall@K、MRR、引用命中和越权召回。"""

    def test_evaluate_cases_calculates_quality_and_security_metrics(self):
        """命中、无答案和越权结果应分别体现在评测报告中。"""
        # Arrange
        cases = [
            {"query": "GMV", "relevant_ids": ["doc-1"], "authorized_ids": ["doc-1", "doc-2"]},
            {"query": "无答案", "relevant_ids": [], "authorized_ids": ["doc-3"]},
            {"query": "越权", "relevant_ids": ["doc-4"], "authorized_ids": ["doc-4"]},
        ]
        retrieved = {
            "GMV": ["doc-2", "doc-1"],
            "无答案": ["doc-3"],
            "越权": ["doc-9"],
        }

        # Act
        report = evaluate_retrieval_cases(cases, retrieved, top_k=2)

        # Assert
        assert report.recall_at_k == 1 / 3
        assert report.mrr_at_k == 1 / 4
        assert report.citation_hit_rate == 1 / 2
        assert report.unauthorized_hits == 1
        assert report.case_count == 3


class TestNdcgAtK:
    """覆盖功能 15.10：NDCG@K 标准折损计算。"""

    def test_ndcg_perfect_ranking_returns_one(self):
        """相关文档全部排在前位且按理想顺序时 NDCG 应为 1。"""
        # Arrange / Act / Assert
        assert ndcg_at_k(["a", "b", "x"], {"a"}, 3) == pytest.approx(1.0)
        assert ndcg_at_k(["b", "a", "x"], {"a", "b"}, 3) == pytest.approx(1.0)

    def test_ndcg_discount_follows_log2_rank(self):
        """折损必须按 log2(rank+1)：相关文档排第 2 位时 DCG = 1/log2(3)。"""
        # Arrange / Act / Assert
        expected = 1.0 / math.log2(3)
        assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(expected)
        assert ndcg_at_k(["x", "a"], {"a"}, 5) == pytest.approx(expected)

    def test_ndcg_normalizes_by_ideal_dcg(self):
        """理想 DCG 按 min(|relevant|, k) 条满分排名计算。"""
        # Arrange
        # relevant={b,c}，召回 [a,b,c] 截断 k=2：DCG=1/log2(3)，IDCG=1+1/log2(3)
        expected = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))

        # Act / Assert
        assert ndcg_at_k(["a", "b", "c"], {"b", "c"}, 2) == pytest.approx(expected)

    def test_ndcg_edge_cases(self):
        """空召回、空相关标注返回 0，k 非正抛出 ValueError。"""
        # Arrange / Act / Assert
        assert ndcg_at_k([], {"a"}, 3) == 0.0
        assert ndcg_at_k(["a"], set(), 3) == 0.0
        assert ndcg_at_k(["a", "b"], {"b"}, 1) == 0.0
        with pytest.raises(ValueError):
            ndcg_at_k(["a"], {"a"}, 0)


class TestTableAndColumnRecall:
    """覆盖功能 15.10：表/列级宏平均 Recall@K。"""

    def test_table_recall_macro_average_at_each_k(self):
        """宏平均按案例独立计算后取均值，空标注案例不计入分母。"""
        # Arrange
        cases = [
            {"case_id": "c1", "relevant_tables": ["orders", "users"]},
            {"case_id": "c2", "relevant_tables": ["payments"]},
            {"case_id": "c3", "relevant_tables": []},
        ]
        retrieved = {
            "c1": ["orders", "products", "users", "payments"],
            "c2": ["products", "payments", "orders"],
            "c3": ["orders"],
        }

        # Act
        result = evaluate_table_recall(cases, retrieved, ks=(1, 3, 5))

        # Assert
        # c1@1: 1/2；c2@1: 0/1 → 0.25
        assert result["recall@1"] == pytest.approx(0.25)
        # c1@3: 2/2；c2@3: 1/1 → 1.0
        assert result["recall@3"] == pytest.approx(1.0)
        assert result["recall@5"] == pytest.approx(1.0)

    def test_table_recall_missing_case_counts_as_zero(self):
        """召回映射缺失的案例按 0 召回计入宏平均。"""
        # Arrange
        cases = [{"case_id": "c1", "relevant_tables": ["orders"]}]

        # Act
        result = evaluate_table_recall(cases, {}, ks=(5,))

        # Assert
        assert result["recall@5"] == 0.0

    def test_table_recall_no_labeled_cases_returns_zero(self):
        """全部案例无相关标注时指标为 0 而非除零。"""
        # Arrange / Act
        result = evaluate_table_recall([{"case_id": "c1", "relevant_tables": []}], {"c1": ["orders"]}, ks=(3,))

        # Assert
        assert result["recall@3"] == 0.0

    def test_column_recall_with_table_column_identifiers(self):
        """列召回按 table.column 标识匹配。"""
        # Arrange
        cases = [
            {"case_id": "c1", "relevant_columns": ["orders.order_amount", "orders.pay_status"]},
        ]
        retrieved = {"c1": ["orders.pay_status", "payments.pay_status", "orders.order_amount"]}

        # Act
        result = evaluate_column_recall(cases, retrieved, ks=(1, 2, 5))

        # Assert
        assert result["recall@1"] == pytest.approx(0.5)
        # 前 2 条仅命中一条相关列（第二条是同名干扰列 payments.pay_status）
        assert result["recall@2"] == pytest.approx(0.5)
        assert result["recall@5"] == pytest.approx(1.0)

    def test_recall_rejects_invalid_k(self):
        """k 非正必须抛出 ValueError。"""
        # Arrange / Act / Assert
        with pytest.raises(ValueError):
            evaluate_table_recall([], {}, ks=(0,))
        with pytest.raises(ValueError):
            evaluate_column_recall([], {}, ks=(-1,))


class TestJoinPathCoverage:
    """覆盖功能 15.10：JOIN 路径覆盖与桥接表命中率。"""

    def test_join_coverage_with_bridging_paths(self):
        """必需表被路径覆盖的比例、完全覆盖率与桥接命中率应分别计算。"""
        # Arrange
        cases = [
            {"case_id": "c1", "relevant_tables": ["users", "order_refunds"], "required_join_tables": ["orders"]},
            {"case_id": "c2", "relevant_tables": ["workshops", "fault_records"], "required_join_tables": ["production_lines", "devices"]},
            {"case_id": "c3", "relevant_tables": ["orders"], "required_join_tables": []},
        ]
        paths = {
            "c1": [{"tables": ["users", "orders", "order_refunds"]}],
            "c2": [{"tables": ["workshops", "production_lines", "devices", "fault_records"]}],
            "c3": [],
        }

        # Act
        result = evaluate_join_path_coverage(cases, paths)

        # Assert
        assert result["join_case_count"] == 2.0
        assert result["join_coverage_rate"] == pytest.approx(1.0)
        assert result["join_complete_rate"] == pytest.approx(1.0)
        # 桥接表（required - relevant）：c1 的 orders、c2 的 production_lines/devices 全命中
        assert result["bridge_table_hit_rate"] == pytest.approx(1.0)

    def test_join_coverage_partial_and_miss(self):
        """部分覆盖与完全缺失应分别体现在比例中。"""
        # Arrange
        cases = [
            {"case_id": "c1", "relevant_tables": ["workshops", "fault_records"], "required_join_tables": ["production_lines", "devices"]},
            {"case_id": "c2", "relevant_tables": ["users", "order_refunds"], "required_join_tables": ["orders"]},
        ]
        paths = {
            "c1": [{"tables": ["workshops", "production_lines"]}],
            "c2": [],
        }

        # Act
        result = evaluate_join_path_coverage(cases, paths)

        # Assert
        # c1: 1/2；c2: 0/1 → 0.25
        assert result["join_coverage_rate"] == pytest.approx(0.25)
        assert result["join_complete_rate"] == pytest.approx(0.0)
        assert result["bridge_table_hit_rate"] == pytest.approx(0.25)

    def test_join_coverage_supports_schema_join_path_objects(self):
        """路径为带 tables 属性的对象（SchemaJoinPath 形态）时同样可计算。"""
        # Arrange
        class FakePath:
            def __init__(self, tables: list[str]) -> None:
                self.tables = tables

        cases = [{"case_id": "c1", "relevant_tables": ["departments", "maintenance_orders"], "required_join_tables": ["employees"]}]
        paths = {"c1": [FakePath(["departments", "employees", "maintenance_orders"])]}

        # Act
        result = evaluate_join_path_coverage(cases, paths)

        # Assert
        assert result["bridge_table_hit_rate"] == pytest.approx(1.0)

    def test_join_coverage_without_join_cases_is_zero(self):
        """无多表案例时指标为 0 而非除零。"""
        # Arrange / Act
        result = evaluate_join_path_coverage([{"case_id": "c1", "relevant_tables": ["orders"], "required_join_tables": []}], {"c1": []})

        # Assert
        assert result["join_coverage_rate"] == 0.0
        assert result["bridge_table_hit_rate"] == 0.0


class TestFewShotHitRate:
    """覆盖功能 15.10：Few-shot 模板命中率。"""

    def test_few_shot_hit_rate_counts_top_k_hits(self):
        """前 K 条命中任一相关模板即算命中，K 截断生效。"""
        # Arrange
        cases = [
            {"case_id": "c1", "relevant_template_ids": ["tpl-001"]},
            {"case_id": "c2", "relevant_template_ids": ["tpl-002"]},
            {"case_id": "c3", "relevant_template_ids": []},
        ]
        retrieved = {
            "c1": ["tpl-009", "tpl-001"],
            "c2": ["tpl-007", "tpl-008"],
            "c3": ["tpl-001"],
        }

        # Act
        result_k2 = evaluate_few_shot_hit_rate(cases, retrieved, k=2)
        result_k1 = evaluate_few_shot_hit_rate(cases, retrieved, k=1)

        # Assert
        # c1 在第 2 位命中 → k=2 命中率 1/2；k=1 时不命中 → 0
        assert result_k2 == pytest.approx(0.5)
        assert result_k1 == 0.0

    def test_few_shot_hit_rate_without_labeled_cases_is_zero(self):
        """无带标注案例时命中率为 0。"""
        # Arrange / Act / Assert
        assert evaluate_few_shot_hit_rate([{"case_id": "c1", "relevant_template_ids": []}], {"c1": ["tpl-001"]}, k=3) == 0.0

    def test_few_shot_hit_rate_rejects_invalid_k(self):
        """k 非正必须抛出 ValueError。"""
        # Arrange / Act / Assert
        with pytest.raises(ValueError):
            evaluate_few_shot_hit_rate([], {}, k=0)


class TestLatencyPercentiles:
    """覆盖功能 15.10：延迟分位数（p50/p95 线性插值）与均值。"""

    def test_percentiles_match_linear_interpolation(self):
        """p50/p95 采用线性插值，与 numpy 默认 percentile 语义一致。"""
        # Arrange
        values = [float(value) for value in range(1, 101)]

        # Act
        result = compute_latency_percentiles(values)

        # Assert
        assert result["p50"] == pytest.approx(50.5)
        assert result["p95"] == pytest.approx(95.05)
        assert result["mean"] == pytest.approx(50.5)

    def test_percentiles_single_value_and_empty(self):
        """单元素与空输入应安全返回。"""
        # Arrange / Act / Assert
        assert compute_latency_percentiles([7.5]) == {"p50": 7.5, "p95": 7.5, "mean": 7.5}
        assert compute_latency_percentiles([]) == {"p50": 0.0, "p95": 0.0, "mean": 0.0}


class TestHybridRetrievalReport:
    """覆盖功能 15.10/15.11：混合检索聚合报告与失败归因。"""

    # 方法作用：构造固定标注与逐案例结果。
    @staticmethod
    def _build_inputs() -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
        cases = [
            {"case_id": "c1", "relevant_tables": ["orders", "users"], "relevant_knowledge_ids": ["kb-001"], "relevant_template_ids": ["tpl-001"]},
            {"case_id": "c2", "relevant_tables": ["payments"]},
            {"case_id": "c3", "relevant_tables": ["devices"], "required_join_tables": ["production_lines", "devices"]},
        ]
        results = {
            "c1": {
                "retrieved_tables": ["orders", "products", "users"],
                "retrieved_columns": ["orders.order_amount"],
                "retrieved_knowledge_ids": ["kb-001", "kb-002"],
                "retrieved_template_ids": ["tpl-001"],
                "join_paths": [],
                "unauthorized_count": 0,
                "total_retrieved": 3,
                "latency_ms": 10.0,
                "embedding_calls": 1,
                "context_chars": 500,
            },
            "c2": {
                "retrieved_tables": ["orders"],
                "retrieved_columns": [],
                "retrieved_knowledge_ids": [],
                "retrieved_template_ids": [],
                "join_paths": [],
                "unauthorized_count": 1,
                "total_retrieved": 2,
                "latency_ms": 20.0,
                "embedding_calls": 1,
                "context_chars": 300,
            },
            "c3": {
                "retrieved_tables": ["devices"],
                "retrieved_columns": [],
                "retrieved_knowledge_ids": [],
                "retrieved_template_ids": [],
                "join_paths": [{"tables": ["workshops", "production_lines"]}],
                "unauthorized_count": 0,
                "total_retrieved": 1,
                "latency_ms": 30.0,
                "embedding_calls": 1,
                "context_chars": 200,
            },
        }
        return cases, results

    def test_evaluate_hybrid_cases_aggregates_all_metrics(self):
        """召回/NDCG/MRR/越权率/延迟/上下文等指标应按宏平均与比例聚合。"""
        # Arrange
        cases, results = self._build_inputs()

        # Act
        report = evaluate_hybrid_cases("dense_only", cases, results, k=3)

        # Assert
        assert report.mode == "dense_only"
        assert report.case_count == 3
        assert report.evaluated_case_count == 3
        # c1 全命中 rank1；c2 payments 未召回；c3 devices rank1
        assert report.table_recall["recall@3"] == pytest.approx((1.0 + 0.0 + 1.0) / 3)
        # c1 的两个相关表分布在 rank1/rank3，NDCG 按 log2 折损 < 1
        ndcg_c1 = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
        assert report.ndcg == pytest.approx((ndcg_c1 + 0.0 + 1.0) / 3)
        assert report.mrr_at_k == pytest.approx((1.0 + 0.0 + 1.0) / 3)
        assert report.knowledge_recall_at_k == pytest.approx(1.0)
        assert report.unauthorized_hits == 1
        assert report.unauthorized_rate == pytest.approx(1 / 6)
        assert report.embedding_calls == 3
        assert report.avg_context_chars == pytest.approx(1000 / 3)
        assert report.latency_ms["p50"] == pytest.approx(20.0)
        assert report.recall_miss_count == 1
        assert report.rank_error_count == 0
        assert report.join_miss_count == 1

    def test_evaluate_hybrid_cases_rank_error_attribution(self):
        """相关表召回但排在 K 外时应归因为 rank_error 而非 recall_miss。"""
        # Arrange
        cases = [{"case_id": "c1", "relevant_tables": ["orders"]}]
        results = {
            "c1": {
                "retrieved_tables": ["products", "payments", "orders"],
                "retrieved_columns": [],
                "retrieved_knowledge_ids": [],
                "retrieved_template_ids": [],
                "join_paths": [],
                "unauthorized_count": 0,
                "total_retrieved": 3,
                "latency_ms": 1.0,
                "embedding_calls": 0,
                "context_chars": 0,
            },
        }

        # Act
        report = evaluate_hybrid_cases("baseline", cases, results, k=2, table_ks=(2, 3))

        # Assert
        assert report.recall_miss_count == 0
        assert report.rank_error_count == 1
        # orders 召回在第 3 位：K=2 之外（rank_error），K=3 内命中
        assert report.table_recall["recall@2"] == 0.0
        assert report.table_recall["recall@3"] == 1.0

    def test_report_to_dict_deep_copies_nested_metrics(self):
        """to_dict 应输出全部字段且嵌套字典为独立拷贝。"""
        # Arrange
        cases, results = self._build_inputs()
        report = evaluate_hybrid_cases("baseline", cases, results, k=3, stale_ids={"kb-017"})

        # Act
        payload = report.to_dict()
        payload["table_recall"]["recall@5"] = 999.0

        # Assert
        assert report.table_recall["recall@5"] != 999.0
        expected_keys = {
            "mode", "case_count", "evaluated_case_count", "table_recall", "column_recall",
            "ndcg", "ndcg_k", "mrr_at_k", "knowledge_recall_at_k", "few_shot_hit_rate",
            "join_coverage", "unauthorized_hits", "unauthorized_rate", "total_retrieved",
            "embedding_calls", "avg_context_chars", "latency_ms", "recall_miss_count",
            "rank_error_count", "join_miss_count", "context_drop_count", "stale_leak_count",
        }
        assert expected_keys <= set(payload)
        assert isinstance(report, HybridRetrievalReport)
        assert payload["stale_leak_count"] == 0

    def test_evaluate_hybrid_cases_empty_inputs(self):
        """空案例列表应返回全 0 报告而不是除零。"""
        # Arrange / Act
        report = evaluate_hybrid_cases("baseline", [], {}, k=5)

        # Assert
        assert report.case_count == 0
        assert report.ndcg == 0.0
        assert report.unauthorized_rate == 0.0
        assert report.latency_ms == {"p50": 0.0, "p95": 0.0, "mean": 0.0}

    def test_evaluate_hybrid_cases_rejects_invalid_k(self):
        """k 非正必须抛出 ValueError。"""
        # Arrange / Act / Assert
        with pytest.raises(ValueError):
            evaluate_hybrid_cases("baseline", [], {}, k=0)
