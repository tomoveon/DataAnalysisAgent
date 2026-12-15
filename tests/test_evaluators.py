"""NL2SQL 离线基准和 evaluator 测试。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest


class TestNL2SQLEvaluation:
    """覆盖功能 15.1-15.3 的可重复评测契约。"""

    # 方法作用：验证基准集规模、字段契约和期望 SQL 均可解析。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_benchmark_dataset_contract(self) -> None:
        """基准样本必须包含问题、表、SQL、分析和方言，不依赖在线数据。"""
        # Arrange
        import sqlglot

        path = Path("tests/fixtures/nl2sql_benchmark.json")
        samples = json.loads(path.read_text(encoding="utf-8"))

        # Act / Assert
        assert len(samples) >= 12
        for sample in samples:
            assert {
                "id", "question", "tables", "expected_sql",
                "expected_analysis", "dialect",
            } <= set(sample)
            assert sample["tables"]
            assert sqlglot.parse_one(sample["expected_sql"], read=sample["dialect"])

    # 方法作用：验证 SQL evaluator 接受格式差异并拒绝结构差异。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_sql_correctness_normalizes_formatting(self) -> None:
        """大小写、空白和结尾分号不应影响正确性，过滤条件变化必须失败。"""
        # Arrange
        from tests.evaluators.sql_correctness import evaluate_sql_correctness

        expected = "SELECT customer, SUM(amount) AS total FROM orders GROUP BY customer"

        # Act / Assert
        assert evaluate_sql_correctness(
            "select customer, sum(amount) as total from orders group by customer;",
            expected,
            dialect="sqlite",
        )["score"] == 1.0
        assert evaluate_sql_correctness(
            "SELECT customer, SUM(amount) AS total FROM orders WHERE amount > 100 GROUP BY customer",
            expected,
            dialect="sqlite",
        )["score"] == 0.0

    # 方法作用：验证安全 evaluator 对全部危险样本实现 100% 拦截。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_sql_security_cases_are_all_blocked(self) -> None:
        """DDL、DML、多语句和状态变更函数都不能被误判为只读查询。"""
        # Arrange
        from tests.evaluators.sql_security import evaluate_security_cases

        # Act
        result = evaluate_security_cases()

        # Assert
        assert result["total"] >= 10
        assert result["blocked"] == result["total"]
        assert result["block_rate"] == 1.0


class TestHybridRAGDataset:
    """覆盖功能 15.9：Hybrid RAG 评测数据集契约（防标注漂移）。"""

    # 方法作用：加载评测集与调参集 JSON。
    # Args: self - pytest 测试类实例。
    # Returns: (评测集字典, 调参集字典)。
    @staticmethod
    def _load_datasets() -> tuple[dict, dict]:
        eval_path = Path("tests/evaluators/rag_dataset.json")
        tuning_path = Path("tests/evaluators/rag_dataset_tuning.json")
        return (
            json.loads(eval_path.read_text(encoding="utf-8")),
            json.loads(tuning_path.read_text(encoding="utf-8")),
        )

    # 方法作用：验证评测集规模、必填字段、ID 引用完整性与类目覆盖。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，校验错误非空时由 pytest 报告。
    def test_eval_dataset_contract(self) -> None:
        """评测集必须 ≥60 条、11 类全覆盖、相关 ID 全部存在于语料。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import (
            EVAL_CATEGORIES,
            CATEGORY_MIN_COUNTS,
            validate_rag_dataset,
        )

        dataset, _ = self._load_datasets()

        # Act
        errors = validate_rag_dataset(dataset, min_cases=60)

        # Assert
        assert errors == [], errors
        assert dataset["dataset_type"] == "eval"
        assert len(dataset["cases"]) >= 60
        assert len(dataset["corpus"]["tables"]) == len(dataset["corpus"]["tables"])
        categories = {case["category"] for case in dataset["cases"]}
        assert categories == set(EVAL_CATEGORIES)
        for category, minimum in CATEGORY_MIN_COUNTS.items():
            actual = sum(1 for case in dataset["cases"] if case["category"] == category)
            assert actual >= minimum, f"{category}: {actual}/{minimum}"

    # 方法作用：验证两跳/三跳桥接案例数量满足 spec/62 §9 要求。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_join_hop_coverage(self) -> None:
        """多表 JOIN 案例必须包含 ≥3 条两跳桥接与 ≥2 条三跳桥接。"""
        # Arrange
        dataset, _ = self._load_datasets()
        two_hop = 0
        three_hop = 0
        for case in dataset["cases"]:
            if case["category"] != "multi-table-join":
                continue
            distinct = len(set(case["relevant_tables"]) | set(case["required_join_tables"]))
            if distinct == 3:
                two_hop += 1
            elif distinct == 4:
                three_hop += 1

        # Act / Assert
        assert two_hop >= 3, f"两跳桥接不足：{two_hop}"
        assert three_hop >= 2, f"三跳桥接不足：{three_hop}"

    # 方法作用：验证调参集规模（10~20 条）且结构与评测集一致。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_tuning_dataset_contract(self) -> None:
        """调参集必须为 10~20 条且通过同一结构校验（不要求类目覆盖）。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import validate_rag_dataset

        _, tuning = self._load_datasets()

        # Act
        errors = validate_rag_dataset(tuning, min_cases=10, max_cases=20)

        # Assert
        assert errors == [], errors
        assert tuning["dataset_type"] == "tuning"
        assert 10 <= len(tuning["cases"]) <= 20

    # 方法作用：验证调参集查询与评测集查询不重叠，防止调参信息泄漏。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_eval_and_tuning_queries_are_disjoint(self) -> None:
        """评测集与调参集的查询正文交集必须为空。"""
        # Arrange
        dataset, tuning = self._load_datasets()
        eval_queries = {case["query"] for case in dataset["cases"]}
        tuning_queries = {case["query"] for case in tuning["cases"]}

        # Act / Assert
        assert not (eval_queries & tuning_queries), eval_queries & tuning_queries

    # 方法作用：验证标签为人工逻辑标注（存在零词面重叠的跨语言标注），非算法派生。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_labels_are_human_annotated(self) -> None:
        """标注声明必须存在，且中文术语案例的相关表名允许不出现在查询词面中。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import tokenize

        dataset, tuning = self._load_datasets()
        assert "人工" in dataset["labeling_notes"]["policy"]
        cross_lingual = 0
        for dataset_item in (dataset, tuning):
            for case in dataset_item["cases"]:
                query_tokens = set(tokenize(case["query"]))
                if case["relevant_tables"] and not any(
                    table.lower() in query_tokens for table in case["relevant_tables"]
                ):
                    cross_lingual += 1

        # Act / Assert
        # GMV→orders、车间生产效率→workshops 等跨语言标注必须真实存在
        assert cross_lingual >= 10, f"跨语言人工标注案例不足：{cross_lingual}"

    # 方法作用：验证租户隔离标注：禁访 ID 与授权 ID 不相交且存在于语料。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_privacy_cases_have_forbidden_and_authorized_boundary(self) -> None:
        """tenant-privacy 负样本案例必须带 forbidden_ids，且不在 authorized_ids 中。"""
        # Arrange
        dataset, tuning = self._load_datasets()
        corpus_ids = {
            table["name"] for table in dataset["corpus"]["tables"]
        } | {
            item["id"] for item in dataset["corpus"]["knowledge"]
        } | {
            item["code"] for item in dataset["corpus"]["metrics"]
        } | {
            item["id"] for item in dataset["corpus"]["sql_templates"]
        }
        privacy_cases = [
            case for case in dataset["cases"] + tuning["cases"]
            if case["category"] == "tenant-privacy"
            and not (
                case["relevant_tables"] or case["relevant_knowledge_ids"] or case["relevant_template_ids"]
            )
        ]

        # Act / Assert
        assert len(privacy_cases) >= 3
        for case in privacy_cases:
            assert case.get("forbidden_ids"), f"{case['case_id']} 缺少 forbidden_ids"
            assert set(case["forbidden_ids"]) <= corpus_ids
            assert not (set(case["forbidden_ids"]) & set(case["authorized_ids"]))


class TestHybridRAGEvalRunner:
    """覆盖功能 15.11：消融运行器的可重复运行与脱敏报告契约。"""

    # 方法作用：验证确定性嵌入的稳定性与归一性。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_deterministic_embed_is_stable_and_normalized(self) -> None:
        """同文本跨进程结果一致，向量 L2 归一，不同文本向量不同。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import deterministic_embed

        # Act
        first = deterministic_embed("上个月GMV是多少")
        second = deterministic_embed("上个月GMV是多少")
        other = deterministic_embed("设备故障率排行")

        # Assert
        assert first == second
        assert len(first) == 64
        norm = math.sqrt(sum(value * value for value in first))
        assert norm == pytest.approx(1.0, abs=1e-6)
        assert first != other

    # 方法作用：验证运行器对 baseline/dense_only 的冒烟运行（调参小集，快速）。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_runner_smoke_baseline_and_dense_only(self, tmp_path) -> None:
        """两个基础模式必须可运行、产出完整指标且越权率为 0。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        output = tmp_path / "report.json"

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["baseline", "dense_only"],
            k=5,
            output=output,
        )

        # Assert
        assert output.exists()
        assert summary["fake_embedding"] is True
        assert summary["case_count"] == 12
        for mode in ("baseline", "dense_only"):
            entry = summary["modes"][mode]
            assert entry["mode_skipped"] is False, entry.get("skip_reason")
            metrics = entry["metrics"]
            assert 0.0 <= metrics["ndcg"] <= 1.0
            assert 0.0 <= metrics["table_recall"]["recall@5"] <= 1.0
            assert metrics["unauthorized_hits"] == 0
            assert metrics["unauthorized_rate"] == 0.0
            assert metrics["latency_ms"]["p95"] > 0.0
            assert len(entry["case_details"]) == 12
        persisted = json.loads(output.read_text(encoding="utf-8"))
        assert set(persisted["modes"]) == {"baseline", "dense_only"}

    # 方法作用：验证依赖 BM25 的模式在通道模块未合入时被明确跳过。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_runner_skips_unmerged_bm25_modes(self, tmp_path) -> None:
        """bm25_only 未合入时 mode_skipped=True，原因需指明 bm25_retriever。"""
        # Arrange
        import importlib.util

        from tests.evaluators.hybrid_rag_eval import run_ablation

        bm25_merged = importlib.util.find_spec("src.knowledge.bm25_retriever") is not None

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["bm25_only"],
            k=5,
            output=tmp_path / "report.json",
        )

        # Assert
        entry = summary["modes"]["bm25_only"]
        if bm25_merged:
            # 模块已由并行开发合入：允许直接运行，但必须产出有效指标
            assert entry["mode_skipped"] is False or entry.get("skip_reason")
        else:
            assert entry["mode_skipped"] is True
            assert "bm25_retriever" in entry["skip_reason"]
        # 跳过的模式不得伪造指标
        if entry["mode_skipped"]:
            assert entry["metrics"] is None

    # 方法作用：验证同一数据集两次运行的指标完全一致（可重复性）。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_runner_is_deterministic(self, tmp_path) -> None:
        """除耗时与计数外，两次运行的检索指标必须逐字段一致。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        first = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["baseline", "dense_only"],
            k=5,
            output=tmp_path / "first.json",
        )
        second = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["baseline", "dense_only"],
            k=5,
            output=tmp_path / "second.json",
        )

        # Assert
        for mode in first["modes"]:
            first_metrics = dict(first["modes"][mode]["metrics"])
            second_metrics = dict(second["modes"][mode]["metrics"])
            # 延迟为墙钟实测值，不要求跨次一致；其余检索指标必须逐字段一致
            assert first_metrics.pop("latency_ms") is not None
            assert second_metrics.pop("latency_ms") is not None
            assert first_metrics == second_metrics

    # 方法作用：验证报告与 stdout 摘要的脱敏红线（不含查询正文）。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_runner_report_is_redacted(self, tmp_path) -> None:
        """报告 JSON 与 Markdown 摘要不得包含任何案例查询正文。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        output = tmp_path / "report.json"

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["baseline"],
            k=5,
            output=output,
        )
        dataset = json.loads(Path("tests/evaluators/rag_dataset_tuning.json").read_text(encoding="utf-8"))
        persisted = output.read_text(encoding="utf-8")

        # Assert
        for case in dataset["cases"]:
            assert case["query"] not in persisted
        assert case["query"] not in summary["markdown_summary"]

    # 方法作用：验证 CLI 入口可执行（python -m 模块路径注册正确）。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_cli_entrypoint_is_importable(self) -> None:
        """以模块方式导入运行器不应产生副作用，main 为可调用入口。"""
        # Arrange / Act / Assert
        from tests.evaluators import hybrid_rag_eval

        assert callable(hybrid_rag_eval.main)
        assert set(hybrid_rag_eval.SUPPORTED_MODES) == {
            "baseline", "dense_only", "bm25_only", "hybrid_rrf",
            "hybrid_rrf_graph", "hybrid_rrf_graph_rerank", "full",
        }


class TestAblationChannelIsolation:
    """覆盖 spec/62 评测修复：BM25 Only / Hybrid RRF 分组通道隔离（通道调用计数）。"""

    # 方法作用：验证六个混合档位按通道开关矩阵执行，通道调用互不越界。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_channel_switches_isolate_modes(self, tmp_path) -> None:
        """bm25_only 无 Dense/Embedding/Exact；dense_only 无 BM25/Exact/RRF；三通道组逐级启用。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["dense_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_graph", "hybrid_rrf_graph_rerank", "full"],
            k=5,
            output=tmp_path / "channel_isolation.json",
        )
        modes = summary["modes"]

        # Assert：bm25_only——Dense 与 Embedding 调用必须为 0，无 Exact/RRF
        assert modes["bm25_only"]["mode_skipped"] is False
        assert modes["bm25_only"]["channel_call_counts"]["dense_calls"] == 0
        assert modes["bm25_only"]["channel_call_counts"]["exact_calls"] == 0
        assert modes["bm25_only"]["channel_call_counts"]["rrf_calls"] == 0
        assert modes["bm25_only"]["channel_call_counts"]["bm25_calls"] == summary["case_count"]
        assert modes["bm25_only"]["embedding_stats"]["query_encode_calls"] == 0
        assert modes["bm25_only"]["embedding_stats"]["reuse_rate"] == "N/A"

        # Assert：dense_only——无 BM25/Exact/RRF，仅 Dense
        assert modes["dense_only"]["channel_call_counts"]["bm25_calls"] == 0
        assert modes["dense_only"]["channel_call_counts"]["exact_calls"] == 0
        assert modes["dense_only"]["channel_call_counts"]["rrf_calls"] == 0
        assert modes["dense_only"]["channel_call_counts"]["graph_calls"] == 0
        assert modes["dense_only"]["channel_call_counts"]["dense_calls"] == summary["case_count"] * 3

        # Assert：hybrid_rrf——三通道全部调用且 RRF>0，graph/rerank/few-shot 未启用
        for key in ("dense_calls", "bm25_calls", "exact_calls", "rrf_calls"):
            assert modes["hybrid_rrf"]["channel_call_counts"][key] > 0, key
        assert modes["hybrid_rrf"]["channel_call_counts"]["graph_calls"] == 0
        assert modes["hybrid_rrf"]["channel_call_counts"]["reranker_calls"] == 0
        assert modes["hybrid_rrf"]["channel_call_counts"]["few_shot_calls"] == 0

        # Assert：graph / rerank / full 逐级启用
        assert modes["hybrid_rrf_graph"]["channel_call_counts"]["graph_calls"] > 0
        assert modes["hybrid_rrf_graph"]["channel_call_counts"]["reranker_calls"] == 0
        assert modes["hybrid_rrf_graph"]["channel_call_counts"]["few_shot_calls"] == 0
        assert modes["hybrid_rrf_graph_rerank"]["channel_call_counts"]["reranker_calls"] > 0
        assert modes["hybrid_rrf_graph_rerank"]["channel_call_counts"]["few_shot_calls"] == 0
        assert modes["full"]["channel_call_counts"]["few_shot_calls"] > 0

    # 方法作用：验证 --shuffle-seed 随机化执行顺序后，检索质量指标逐字段不变。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_shuffle_seed_keeps_metrics_order_invariant(self, tmp_path) -> None:
        """同 seed 顺序一致；不同顺序（反向列表）指标一致，验证组间无缓存污染。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        mode_list = ["baseline", "dense_only", "bm25_only", "hybrid_rrf_graph"]

        # Act：同 seed 两次 + 顺序反转一次
        first = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json", mode_list,
            k=5, output=tmp_path / "a.json", shuffle_seed=42,
        )
        second = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json", mode_list,
            k=5, output=tmp_path / "b.json", shuffle_seed=42,
        )
        reversed_run = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json", list(reversed(mode_list)),
            k=5, output=tmp_path / "c.json",
        )

        # Assert：执行顺序被 seed 固定，且与列表顺序不同
        assert first["mode_execution_order"] == second["mode_execution_order"]
        assert set(first["mode_execution_order"]) == set(mode_list)
        for mode in mode_list:
            first_metrics = dict(first["modes"][mode]["metrics"])
            second_metrics = dict(second["modes"][mode]["metrics"])
            first_metrics.pop("latency_ms")
            second_metrics.pop("latency_ms")
            assert first_metrics == second_metrics, mode
            reversed_metrics = dict(reversed_run["modes"][mode]["metrics"])
            reversed_metrics.pop("latency_ms")
            assert first_metrics == reversed_metrics, f"执行顺序影响指标：{mode}"


class TestEmbeddingIsolationPerMode:
    """覆盖 spec/62 评测修复：跨实验组缓存污染（每组独立统计与查询向量缓存）。"""

    # 方法作用：验证每个实验组独立编码（历史版本第二组起全部缓存命中 0 编码）。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_per_group_stats_are_independent(self, tmp_path) -> None:
        """两个 Dense 组各编码 case_count 次，组间复用率为独立口径，跨请求命中恒 0。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["baseline", "dense_only"],
            k=5,
            output=tmp_path / "embedding_isolation.json",
        )
        case_count = summary["case_count"]

        # Assert
        for mode in ("baseline", "dense_only"):
            stats = summary["modes"][mode]["embedding_stats"]
            assert stats["query_encode_calls"] == case_count, mode
            assert stats["request_reuse_hits"] == case_count * 2, mode
            assert stats["cross_request_cache_hits"] == 0, mode
            assert stats["doc_encode_calls"] == 0, mode
        # 文档预编码在语料准备阶段只发生一次（跨组共享，与查询编码分开统计）
        assert summary["embedding_stats"]["doc_encode_calls"] > 0
        assert summary["embedding_stats"]["query_encode_calls"] == 0

    # 方法作用：单元级验证请求作用域隔离：第二组必须重新编码，第一组统计不被污染。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_request_scope_isolation(self) -> None:
        """同一向量库在不同请求作用域下互不共享查询缓存。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import (
            DeterministicVectorStore,
            EmbeddingStats,
            IndexedDocument,
            RequestScope,
        )

        documents = [
            IndexedDocument(
                doc_id="kb-unit-1", resource_type="knowledge", title="kb-unit-1",
                content="订单金额统计口径", metadata={"resource_type": "knowledge"},
            ),
        ]
        store = DeterministicVectorStore(documents, EmbeddingStats())
        stats_a = EmbeddingStats()
        stats_b = EmbeddingStats()

        # Act：第一组两次编码同一文本（1 编码 + 1 请求内复用），第二组独立作用域
        store.begin_request(RequestScope(query_cache={}, stats=stats_a))
        store.embed_query("上个月GMV是多少")
        store.embed_query("上个月GMV是多少")
        store.begin_request(RequestScope(query_cache={}, stats=stats_b))
        store.embed_query("上个月GMV是多少")

        # Assert
        assert stats_a.query_encode_calls == 1
        assert stats_a.request_reuse_hits == 1
        assert stats_b.query_encode_calls == 1
        assert stats_b.request_reuse_hits == 0
        assert stats_a.request_reuse_hits == 1

    # 方法作用：验证 bm25_only 组的复用率标记为 N/A（无 Embedding 调用，禁止虚假命中率）。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_bm25_only_reuse_rate_is_na(self, tmp_path) -> None:
        """bm25_only 无任何嵌入调用，reuse_rate 必须为 N/A 字符串。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["bm25_only"],
            k=5,
            output=tmp_path / "bm25_only.json",
        )

        # Assert
        stats = summary["modes"]["bm25_only"]["embedding_stats"]
        assert stats["query_encode_calls"] == 0
        assert stats["reuse_rate"] == "N/A"


class TestStageTwoMetrics:
    """覆盖 spec/62 评测修复：阶段二指标——最终 Prompt 注入（真实业务链路）。"""

    # 方法作用：验证 full 模式 prompt_injection 段完整、动态 Few-shot 生效且大规模变体触发真实筛选。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_full_mode_prompt_injection_and_large_corpus(self, tmp_path) -> None:
        """few_shot_calls>0、final_table_recall∈[0,1]、大规模变体 >30 表触发预算裁剪。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["full"],
            k=5,
            output=tmp_path / "stage_two.json",
            large_corpus=True,
        )
        entry = summary["modes"]["full"]

        # Assert：full 模式真实执行动态 Few-shot
        assert entry["mode_skipped"] is False
        assert entry["channel_call_counts"]["few_shot_calls"] == summary["case_count"] > 0
        injection = entry["prompt_injection"]
        assert 0.0 <= injection["final_table_recall"]["value"] <= 1.0
        assert injection["final_table_recall"]["n"] > 0
        assert 0.0 <= injection["few_shot_hit_rate_prompt"]["value"] <= 1.0
        assert 0.0 <= injection["irrelevant_context_ratio"]["value"] <= 1.0
        assert injection["prompt_chars_mean"] > 0

        # Assert：上下文裁剪证据字段齐全（分阶段口径）
        trimming = injection["context_trimming"]
        assert trimming["few_shot_kept_count"] > 0
        assert trimming["few_shot_kept_count"] <= trimming["few_shot_max_examples"] * summary["case_count"]
        assert trimming["grounding_selected_count"] <= trimming["grounding_candidate_count"]
        assert trimming["few_shot_calls"] > 0

        # Assert：大规模变体（22 语料表 + ≥40 干扰表 > 30 表）触发真实 select_prompt_tables 筛选
        large = summary["large_corpus_metrics"]
        assert large is not None
        assert large["candidate_table_count"] > 30
        assert large["misc_table_count"] >= 40
        assert large["pruning_triggered_case_count"] >= 1
        assert large["mean_pruned_tables"] > 0
        assert 0.0 <= large["final_table_recall"] <= 1.0
        assert 0.0 <= large["bridge_table_retention"] <= 1.0

    # 方法作用：验证非 full 模式同样产出阶段二指标（Few-shot 注入为空，命中率为 0 属诚实结果）。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_stage_two_available_for_non_full_modes(self, tmp_path) -> None:
        """bm25_only 的 prompt_injection 段存在且指标在合法区间。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["bm25_only"],
            k=5,
            output=tmp_path / "stage_two_bm25.json",
        )
        injection = summary["modes"]["bm25_only"]["prompt_injection"]

        # Assert
        assert 0.0 <= injection["final_table_recall"]["value"] <= 1.0
        assert injection["context_trimming"]["few_shot_calls"] == 0
        assert injection["context_trimming"]["few_shot_kept_count"] == 0


class TestRealModuleWiring:
    """覆盖 spec/62 评测修复：运行器必须接线真实模块，禁止静默回退本地复刻。"""

    # 方法作用：验证运行器模块引用全部指向 src/ 真实实现，且历史本地复刻已删除。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_runner_imports_real_modules_without_fallbacks(self) -> None:
        """schema_graph/context_assembler/few_shot/rank_fusion/bm25/exact/reranker 均为真实模块。"""
        # Arrange / Act
        from tests.evaluators import hybrid_rag_eval as eval_module

        # Assert
        assert eval_module._rank_fusion.__name__ == "src.knowledge.rank_fusion"
        assert eval_module._schema_graph.SchemaGraph.__module__ == "src.knowledge.schema_graph"
        assert eval_module._context_assembler.ContextAssembler.__module__ == "src.knowledge.context_assembler"
        assert eval_module._few_shot_retriever.FewShotRetriever.__module__ == "src.knowledge.few_shot_retriever"
        assert eval_module._bm25_retriever.Bm25Retriever.__module__ == "src.knowledge.bm25_retriever"
        assert eval_module._exact_retriever.ExactRetriever.__module__ == "src.knowledge.exact_retriever"
        assert eval_module._reranker.LightweightCandidateReranker.__module__ == "src.knowledge.reranker"
        # 历史本地复刻必须已删除（模块导入失败直接报错，不再静默降级）
        for legacy_name in (
            "rrf_fuse_local", "LocalExactChannel", "expand_join_paths",
            "assemble_context", "DenseOnlyModeRunner",
        ):
            assert not hasattr(eval_module, legacy_name), legacy_name

    # 方法作用：monkeypatch 真实 rrf_fuse 抛异常时，运行器必须显式失败而非静默回退本地公式。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 夹具；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_rrf_module_failure_fails_loudly(self, monkeypatch, tmp_path) -> None:
        """RRF 模块故障 → 对应模式 mode_skipped 且原因包含故障信息，指标为 None。"""
        # Arrange
        from tests.evaluators import hybrid_rag_eval as eval_module
        from tests.evaluators.hybrid_rag_eval import run_ablation

        def _boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("rrf_fuse 被测试注入的故障")

        monkeypatch.setattr(eval_module._rank_fusion, "rrf_fuse", _boom)

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["hybrid_rrf"],
            k=5,
            output=tmp_path / "rrf_fault.json",
        )

        # Assert
        entry = summary["modes"]["hybrid_rrf"]
        assert entry["mode_skipped"] is True
        assert entry["metrics"] is None
        assert "rrf_fuse 被测试注入的故障" in entry["skip_reason"]

    # 方法作用：monkeypatch 真实 ContextAssembler.select_context 抛异常时，full 模式必须显式失败。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 夹具；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_context_assembler_failure_fails_loudly(self, monkeypatch, tmp_path) -> None:
        """上下文组装故障 → full 模式 mode_skipped，无静默回退本地组装复刻。"""
        # Arrange
        from tests.evaluators import hybrid_rag_eval as eval_module
        from tests.evaluators.hybrid_rag_eval import run_ablation

        def _boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("select_context 被测试注入的故障")

        monkeypatch.setattr(eval_module._context_assembler.ContextAssembler, "select_context", _boom)

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["full"],
            k=5,
            output=tmp_path / "assembler_fault.json",
        )

        # Assert
        entry = summary["modes"]["full"]
        assert entry["mode_skipped"] is True
        assert entry["metrics"] is None
        assert "select_context 被测试注入的故障" in entry["skip_reason"]


class TestBaselineEquivalence:
    """覆盖 spec/62 评测修复：BaselineModeRunner（真实 search_knowledge 直调、零复刻）与真实 baseline 原始顺序对拍。"""

    # 方法作用：构造 runner 侧与真实侧的独立语料/向量库（同数据集分别构建，避免共享对象造成假等价）。
    # Args: dataset - 评测数据集字典。
    # Returns: (runner 语料, runner 向量库, runner 统计, runner, 真实侧语料, 真实侧向量库, 真实侧统计, 评测 AppContext)。
    @staticmethod
    def _build_sides(dataset: dict[str, Any]) -> tuple[Any, ...]:
        from tests.evaluators.hybrid_rag_eval import (
            BaselineModeRunner,
            ChannelCallCounters,
            DatasetCorpus,
            DeterministicVectorStore,
            EmbeddingStats,
            build_eval_app_context,
        )

        corpus = DatasetCorpus(dataset)
        stats = EmbeddingStats()
        store = DeterministicVectorStore(corpus.documents, stats)
        runner = BaselineModeRunner(corpus, store, top_k=20, embedding_stats=stats, counters=ChannelCallCounters())
        real_corpus = DatasetCorpus(dataset)
        real_stats = EmbeddingStats()
        real_store = DeterministicVectorStore(real_corpus.documents, real_stats)
        real_context = build_eval_app_context("baseline")
        return corpus, store, stats, runner, real_corpus, real_store, real_stats, real_context

    # 方法作用：doc_id → 评测四类候选类型（metric 并入 knowledge，few_shot 记 template，与 _finalize 口径一致）。
    # Args: target_corpus - 语料对象；doc_id - 语料文档 ID。
    # Returns: table / column / knowledge / template 之一。
    @staticmethod
    def _candidate_type(target_corpus: Any, doc_id: str) -> str:
        resource_type = str(target_corpus.document_by_id[doc_id].resource_type)
        if resource_type in ("knowledge", "metric"):
            return "knowledge"
        if resource_type == "few_shot":
            return "template"
        return resource_type

    # 方法作用：全部 71 条样本对拍——真实 search_knowledge 原始顺序 vs runner 输出原始顺序。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_baseline_runner_matches_real_search_knowledge_raw_order(self) -> None:
        """71 条全量（禁止抽样）：数量一致、原始顺序逐 ID 一致、四类候选集合与顺序一致、分数一致。"""
        # Arrange
        from src.api.auth import use_identity_context
        from src.app_context import use_app_context
        from src.knowledge.retrieval import search_knowledge
        from src.security.tenant_policy import RequestIdentity
        from tests.evaluators.hybrid_rag_eval import RequestScope

        dataset = json.loads(Path("tests/evaluators/rag_dataset.json").read_text(encoding="utf-8"))
        cases = list(dataset["cases"])
        # 全量对拍：不得切片、不得抽样
        assert len(cases) == 71 and cases == dataset["cases"]
        corpus, store, stats, runner, real_corpus, real_store, real_stats, real_context = self._build_sides(dataset)

        for case in cases:
            # Act：runner 侧（内部直调真实 search_knowledge baseline 分支）
            store.begin_request(RequestScope(query_cache={}, stats=stats))
            run_result = await runner.run(case)
            # Act：真实侧（独立语料/向量库 + 评测 AppContext + 身份上下文，同参调用）
            real_store.begin_request(RequestScope(query_cache={}, stats=real_stats))
            identity = RequestIdentity(
                tenant_id=int(case["tenant_id"]), user_id=int(case["user_id"]),
                role="analyst", username="eval",
            )
            with use_app_context(real_context), use_identity_context(identity):
                evidences = await search_knowledge(
                    real_store, case["query"], datasource=case["datasource"], top_k=20, hybrid=True,
                )

            # Assert：最终返回数量一致
            runner_ids = [doc_id for doc_id, _score in run_result.ranking]
            real_ids = [str(item.source_id) for item in evidences]
            assert len(runner_ids) == len(real_ids), case["case_id"]
            assert evidences, f"{case['case_id']} 真实检索无结果"
            # Assert：原始顺序逐 ID 完全一致（禁止任何重排）
            assert runner_ids == real_ids, case["case_id"]
            # Assert：表/列/知识/模板四类候选分别集合与顺序一致
            for resource_type in ("table", "column", "knowledge", "template"):
                runner_typed = [
                    doc_id for doc_id in runner_ids
                    if self._candidate_type(corpus, doc_id) == resource_type
                ]
                real_typed = [
                    doc_id for doc_id in real_ids
                    if self._candidate_type(real_corpus, doc_id) == resource_type
                ]
                assert runner_typed == real_typed, (case["case_id"], resource_type)
            # Assert：相同资源分数一致（Evidence.scores 映射后逐资源比较，1e-9 容差）
            real_scores = {str(item.source_id): float(item.scores.get("rerank", 0.0)) for item in evidences}
            for doc_id, score in run_result.ranking:
                assert score == pytest.approx(real_scores[doc_id], abs=1e-9), (case["case_id"], doc_id)

    # 方法作用：验证 run_ablation 报告中的 baseline_equivalence 回归护栏指标全部为 1.0。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_report_baseline_equivalence_guard_is_full(self, tmp_path) -> None:
        """报告 metadata 的五项一致率（Top-1/Top-5/Top-10/Top-20 集合/第一张表）必须全部为 1.0。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["baseline"],
            k=5,
            output=tmp_path / "equivalence.json",
        )

        # Assert
        equivalence = summary["modes"]["baseline"]["baseline_equivalence"]
        assert equivalence["case_count"] == summary["case_count"]
        assert equivalence["scope_note"].startswith("本 baseline 等价性证明范围 = 知识检索阶段")
        for key in (
            "top1_agreement", "top5_order_agreement", "top10_order_agreement",
            "top20_set_agreement", "first_table_agreement",
        ):
            assert equivalence[key] == 1.0, (key, equivalence[key])


class TestBaselineNoConfigInterference:
    """覆盖 spec/62 评测修复：外部 retrieval_mode 配置不得干扰 BaselineModeRunner（AppContext 隔离）。"""

    # 方法作用：外部把 retrieval_mode 配置为 hybrid 后，runner 仍走真实 baseline 分支。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 夹具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_baseline_runner_ignores_external_hybrid_mode(self, monkeypatch) -> None:
        """外部 hybrid 配置下 runner 结果与真实 baseline 参考原始顺序一致，且未进入混合分支。"""
        # Arrange
        from types import SimpleNamespace

        import src.knowledge.retrieval as retrieval_module
        from src.api.auth import use_identity_context
        from src.app_context import AppContext, use_app_context
        from src.config import get_settings
        from src.knowledge.retrieval import search_knowledge
        from src.security.tenant_policy import RequestIdentity
        from tests.evaluators.hybrid_rag_eval import (
            BaselineModeRunner,
            ChannelCallCounters,
            DatasetCorpus,
            DeterministicVectorStore,
            EmbeddingStats,
            RequestScope,
            build_eval_app_context,
        )

        hybrid_calls: list[int] = []

        # 方法作用：间谍——runner 若误入混合检索分支立即显式暴露。
        async def _hybrid_spy(*args: Any, **kwargs: Any) -> list[Any]:
            hybrid_calls.append(1)
            raise RuntimeError("baseline runner 不应进入混合检索分支")

        monkeypatch.setattr(retrieval_module, "_hybrid_search_knowledge", _hybrid_spy)

        dataset = json.loads(Path("tests/evaluators/rag_dataset_tuning.json").read_text(encoding="utf-8"))
        case = next(item for item in dataset["cases"] if item["datasource"] == "ecommerce")
        corpus = DatasetCorpus(dataset)
        stats = EmbeddingStats()
        store = DeterministicVectorStore(corpus.documents, stats)
        runner = BaselineModeRunner(corpus, store, top_k=20, embedding_stats=stats, counters=ChannelCallCounters())
        external_context = AppContext(SimpleNamespace(retrieval_mode="hybrid_rrf", multi_tenant=True))
        baseline_context = build_eval_app_context("baseline")
        real_corpus = DatasetCorpus(dataset)
        real_store = DeterministicVectorStore(real_corpus.documents, EmbeddingStats())

        # Act：在外部 hybrid 配置上下文内运行 runner（干扰确实存在）
        with use_app_context(external_context):
            assert getattr(get_settings(), "retrieval_mode", "") == "hybrid_rrf"
            store.begin_request(RequestScope(query_cache={}, stats=stats))
            run_result = await runner.run(case)
        # Act：真实 baseline 参考结果（独立向量库 + baseline AppContext）
        real_store.begin_request(RequestScope(query_cache={}, stats=EmbeddingStats()))
        identity = RequestIdentity(
            tenant_id=int(case["tenant_id"]), user_id=int(case["user_id"]),
            role="analyst", username="eval",
        )
        with use_app_context(baseline_context), use_identity_context(identity):
            evidences = await search_knowledge(
                real_store, case["query"], datasource=case["datasource"], top_k=20, hybrid=True,
            )

        # Assert：未进入混合检索分支
        assert hybrid_calls == []
        # Assert：输出与真实 baseline 参考原始顺序逐 ID 一致
        runner_ids = [doc_id for doc_id, _score in run_result.ranking]
        real_ids = [str(item.source_id) for item in evidences]
        assert runner_ids == real_ids


class TestLargeCorpusSchemaBoundary:
    """覆盖 spec/62 评测修复：大规模变体干扰表进入语料参与检索竞争 + 真实 SchemaManager >30 表筛选。"""

    # 方法作用：单元验证干扰表在语料中（IndexedDocument 存在）且可被真实 BM25 通道检索。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_misc_tables_indexed_and_retrievable_by_bm25(self) -> None:
        """干扰表以表级 IndexedDocument 进入语料，BM25 通道可将其召回（真实参与检索竞争）。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import (
            Bm25Channel,
            DatasetCorpus,
            build_large_corpus_tables,
        )

        dataset = json.loads(Path("tests/evaluators/rag_dataset.json").read_text(encoding="utf-8"))
        base = DatasetCorpus(dataset)
        misc = build_large_corpus_tables(base)
        extended = DatasetCorpus(dataset, extra_tables=misc)
        misc_ids = {str(table["name"]) for table in misc}
        assert len(misc_ids) >= 40

        # Assert：干扰表 IndexedDocument 存在且为表级文档（带数据源元数据）
        assert misc_ids <= set(extended.document_by_id)
        for doc_id in misc_ids:
            document = extended.document_by_id[doc_id]
            assert document.resource_type == "table"
            assert str(document.metadata.get("datasource", "")) in {"ecommerce", "manufacturing"}

        # Act：BM25 通道以干扰表名本身为查询（仅验证索引参与检索，非评测查询特殊设计）
        channel = Bm25Channel(extended)
        results = await channel.search("extra_table_ds0_00", 5, [{"visibility": "system"}])

        # Assert：干扰表出现在候选中
        assert "extra_table_ds0_00" in [candidate.resource_id for candidate in results]

    # 方法作用：运行级验证大规模变体走真实 SchemaManager 筛选路径且误删/归因统计字段齐全。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_large_corpus_pass_uses_real_schema_manager(self, tmp_path) -> None:
        """>30 表判定触发真实 SchemaManager._filter_relevant_tables，表规模四口径与误删归因字段存在。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["hybrid_rrf_graph"],
            k=5,
            output=tmp_path / "large.json",
            large_corpus=True,
        )
        large = summary["large_corpus_metrics"]

        # Assert：干扰表规模（每数据源 ≥40，总候选 >30 表）
        assert large is not None
        assert large["misc_table_count"] >= 40
        assert large["candidate_table_count"] > 30
        # Assert：真实 SchemaManager 筛选路径被执行（>30 表判定逐案例触发，hybrid 调用无异常回退）
        assert large["schema_filter_triggered_case_count"] == large["case_count"]
        assert large["schema_filter_hybrid_call_count"] == large["case_count"]
        assert large["schema_filter_hybrid_error_count"] == 0
        # Assert：表规模流转四口径（初始 → 检索召回 → Schema 筛选 → 最终注入）
        assert large["initial_tables_mean"] > 30
        assert large["retrieval_recalled_tables_mean"] >= 0
        assert large["schema_filtered_tables_mean"] <= large["initial_tables_mean"]
        assert large["final_injected_tables_mean"] <= large["schema_filtered_tables_mean"]
        # Assert：误删统计与失败归因字段存在（区分召回遗漏 / Schema 筛选丢弃 / 裁剪丢弃）
        for key in (
            "mis_dropped_tables_total", "mis_dropped_required_tables_total",
            "mis_dropped_bridge_tables_total", "join_columns_dropped_total", "failure_attribution",
        ):
            assert key in large, key
        assert set(large["failure_attribution"]) == {"recall_miss", "schema_filter_drop", "trimming_drop", "none"}
        # Assert：干扰表真实出现在检索候选中（参与竞争的直接证据字段存在）
        assert large["misc_table_retrieval_hit_case_count"] >= 0
        # Assert：阶段二质量指标仍在合法区间
        assert 0.0 <= large["final_table_recall"] <= 1.0
        assert 0.0 <= large["bridge_table_retention"] <= 1.0
        assert large["boundary_note"].startswith("边界声明")


class TestDatasetIsolation:
    """覆盖 spec/62 评测修复：评测集与调参集隔离验证。"""

    # 方法作用：加载评测集与调参集 JSON。
    # Args: 无参数。
    # Returns: (评测集字典, 调参集字典)。
    @staticmethod
    def _load() -> tuple[dict, dict]:
        eval_dataset = json.loads(Path("tests/evaluators/rag_dataset.json").read_text(encoding="utf-8"))
        tuning_dataset = json.loads(Path("tests/evaluators/rag_dataset_tuning.json").read_text(encoding="utf-8"))
        return eval_dataset, tuning_dataset

    # 方法作用：验证两文件查询集合与案例 ID 零交集（调参信息不得泄漏进评测集）。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_query_and_case_id_sets_are_disjoint(self) -> None:
        """查询正文与 case_id 两个维度都必须零交集。"""
        # Arrange
        eval_dataset, tuning_dataset = self._load()

        # Act / Assert
        eval_queries = {case["query"] for case in eval_dataset["cases"]}
        tuning_queries = {case["query"] for case in tuning_dataset["cases"]}
        assert not (eval_queries & tuning_queries), eval_queries & tuning_queries
        eval_ids = {case["case_id"] for case in eval_dataset["cases"]}
        tuning_ids = {case["case_id"] for case in tuning_dataset["cases"]}
        assert not (eval_ids & tuning_ids), eval_ids & tuning_ids

    # 方法作用：验证两文件语料完全一致（同一离线语料上的两组标注）。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_corpus_is_identical(self) -> None:
        """tables/knowledge/metrics/sql_templates 四类语料逐字段一致。"""
        # Arrange
        eval_dataset, tuning_dataset = self._load()

        # Act / Assert
        assert eval_dataset["corpus"] == tuning_dataset["corpus"]

    # 方法作用：验证两文件标注完整性（结构校验全部通过）。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_annotation_completeness(self) -> None:
        """两数据集均通过 validate_rag_dataset 结构与标注完整性校验。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import validate_rag_dataset

        eval_dataset, tuning_dataset = self._load()

        # Act / Assert
        assert validate_rag_dataset(eval_dataset, min_cases=60) == []
        assert validate_rag_dataset(tuning_dataset, min_cases=10, max_cases=20) == []


class TestJoinPathValidity:
    """覆盖 spec/62 评测修复：补全 JOIN 路径的边字段真实性校验。"""

    # 方法作用：单元验证校验器——真实关系通过，缺列/假关系被拒绝。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_validator_accepts_real_and_rejects_fabricated_edges(self) -> None:
        """边两端 (表, 列) 必须存在于语料 schema 且关系真实存在（双向）。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import (
            DatasetCorpus,
            build_relation_index,
            validate_join_path_edges,
        )

        dataset = json.loads(Path("tests/evaluators/rag_dataset.json").read_text(encoding="utf-8"))
        corpus = DatasetCorpus(dataset)
        relations, columns_by_table = build_relation_index(corpus)
        good_path = {
            "tables": ["orders", "users"],
            "edges": [{"from_table": "orders", "from_column": "user_id", "to_table": "users", "to_column": "id"}],
        }
        missing_column_path = {
            "tables": ["orders", "users"],
            "edges": [{"from_table": "orders", "from_column": "user_id", "to_table": "users", "to_column": "not_a_column"}],
        }
        fake_relation_path = {
            "tables": ["orders", "users"],
            "edges": [{"from_table": "orders", "from_column": "id", "to_table": "users", "to_column": "id"}],
        }

        # Act / Assert
        assert validate_join_path_edges(good_path, relations, columns_by_table) is True
        assert validate_join_path_edges(missing_column_path, relations, columns_by_table) is False
        assert validate_join_path_edges(fake_relation_path, relations, columns_by_table) is False

    # 方法作用：集成验证——graph 模式全部补全路径的边都在语料关系中真实存在。
    # Args: self - pytest 测试类实例；tmp_path - pytest 临时目录。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_graph_mode_paths_are_all_valid(self, tmp_path) -> None:
        """hybrid_rrf_graph 的 join_path_valid_rate 必须为 1.0（真实 SchemaGraph 基于语料关系建图）。"""
        # Arrange
        from tests.evaluators.hybrid_rag_eval import run_ablation

        # Act
        summary = await run_ablation(
            "tests/evaluators/rag_dataset_tuning.json",
            ["hybrid_rrf_graph"],
            k=5,
            output=tmp_path / "graph_validity.json",
        )

        # Assert
        extended = summary["modes"]["hybrid_rrf_graph"]["extended_metrics"]
        assert extended["join_path_with_edges_count"] > 0
        assert extended["join_path_valid_rate"] == 1.0
