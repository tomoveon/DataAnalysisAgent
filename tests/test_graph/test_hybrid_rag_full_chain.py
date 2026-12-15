"""Hybrid RAG 全链路集成测试（spec/62 验收链路）。

用户问题 → Schema 混合检索（BM25+词面+图补全）→ JOIN 路径传递 →
Schema/枚举上下文组装 → SQL 生成 Prompt（Fake LLM）→ SQL AST 与
Schema 校验（桥接表不再被视为幻觉）。默认不调用远程 LLM。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.datasource.schema_snapshot import ColumnInfo, SchemaSnapshot, TableRelation, TableSchema


# 构造 40 张表的电商快照：departments→employees→orders 核心链 + 无关表。
# Args: 无。
# Returns: SchemaSnapshot。
def _big_snapshot() -> SchemaSnapshot:
    tables: list[TableSchema] = []
    for index in range(37):
        tables.append(
            TableSchema(
                f"misc_{index:02d}",
                description=f"无关表 {index}",
                columns=[ColumnInfo("id", "INT")],
            )
        )
    tables.append(
        TableSchema(
            "departments",
            description="部门表",
            columns=[ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("dept_name", "VARCHAR", comment="部门名称")],
            relations=[TableRelation(target_table="employees", join_key="id", relation_type="many_to_one", target_column="department_id")],
        )
    )
    tables.append(
        TableSchema(
            "employees",
            description="员工表",
            columns=[
                ColumnInfo("id", "INT", is_primary_key=True),
                ColumnInfo("department_id", "INT"),
                ColumnInfo("emp_name", "VARCHAR"),
            ],
            relations=[TableRelation(target_table="orders", join_key="id", relation_type="many_to_one", target_column="employee_id")],
        )
    )
    tables.append(
        TableSchema(
            "orders",
            description="订单表",
            columns=[
                ColumnInfo("id", "INT", is_primary_key=True),
                ColumnInfo("employee_id", "INT"),
                ColumnInfo("amount", "DECIMAL", comment="订单金额"),
                ColumnInfo("pay_status", "TINYINT", comment="支付状态 1 已支付"),
            ],
        )
    )
    return SchemaSnapshot(tables)


# 构造带混合筛选能力的 SchemaManager 替身包装。
# Args: monkeypatch - pytest 工具；mode - 检索模式。
# Returns: 无（直接完成 monkeypatch）。
def _patch_schema_fetch(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    import src.knowledge.retrieval as retrieval_module
    import src.knowledge.schema_manager as schema_manager_module

    manager = schema_manager_module.SchemaManager(datasource_cache=SimpleNamespace())
    snapshot = _big_snapshot()

    async def fake_fetch(datasource_name: str, user_query: str = "", *, tenant_id: int | None = None):
        return await manager._filter_relevant_tables(
            snapshot, user_query, datasource_name, tenant_id=tenant_id
        )

    monkeypatch.setattr(
        schema_manager_module, "get_schema_manager", lambda: SimpleNamespace(get_or_fetch_schema=fake_fetch)
    )
    monkeypatch.setattr(retrieval_module, "_resolve_retrieval_mode", lambda: mode)

    from src.knowledge.hybrid_retriever import HybridRetriever
    from src.knowledge.retrieval_contracts import (
        Bm25Config,
        ExactMatchConfig,
        GraphConfig,
        RrfFusionConfig,
        RetrievalConfig,
    )

    config = RetrievalConfig(
        mode=mode,  # type: ignore[arg-type]
        dense_top_k=10,
        rrf=RrfFusionConfig(k=60, top_k=50),
        bm25=Bm25Config(top_k=10, max_docs=1000),
        exact=ExactMatchConfig(top_k=10),
        graph=GraphConfig(max_hops=3, max_expanded_tables=8),
    )
    monkeypatch.setattr(
        retrieval_module, "_get_hybrid_runtime", lambda _settings: (HybridRetriever(config), config)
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


class TestHybridRagFullChain:
    """覆盖检索升级验收链路：问题 → 混合 Schema 检索 → 上下文 → SQL 校验。"""

    # 验证全链路：混合检索选中核心表、图补全桥接表、JOIN 路径进入 state、
    # 桥接表 SQL 通过幻觉校验且 Prompt 包含 JOIN 字段。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_question_to_validated_sql_with_bridge_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_fetch(monkeypatch, "hybrid_rrf_graph")
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        from src.graph.nodes.retrieve_schema import KnowledgeContext

        monkeypatch.setattr(
            retrieve_module,
            "_load_knowledge_context",
            AsyncMock(return_value=KnowledgeContext("GMV 口径：已支付订单金额总和", [])),
        )
        state: dict[str, Any] = {
            "datasource": "ecommerce",
            "user_query": "统计每个部门的销售总额",
            "tenant_id": 1,
            "user_id": 1,
            "user_role": "tenant_user",
            "intent": "aggregation",
            "session_id": "chain-1",
            "retry_count": 0,
        }

        # Act：retrieve_schema_node（真实混合筛选 + JOIN 路径写回）
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：核心表与桥接表都进入 relevant_tables
        table_names = {table["name"] for table in result["relevant_tables"]}
        assert {"departments", "orders"} <= table_names
        assert "employees" in table_names
        # Assert 2：JOIN 路径写入 state 且包含桥接表与两端字段
        join_paths = result["schema_join_paths"]
        assert join_paths, "JOIN 路径必须写回 state"
        path_tables = {name.lower() for path in join_paths for name in path["tables"]}
        assert "employees" in path_tables
        edge_columns = {
            (edge["from_column"].lower(), edge["to_column"].lower())
            for path in join_paths
            for edge in path["edges"]
        }
        assert any("department_id" in pair or "employee_id" in pair for pair in edge_columns)

        # Act：JOIN 保护裁剪（极小预算模拟极端模型窗口）
        from src.graph.nodes.generate_sql import (
            _join_path_protections,
            select_prompt_tables,
        )

        protected, protected_columns, gap_note = _join_path_protections(join_paths, result["relevant_tables"])
        prompt_tables = select_prompt_tables(
            result["relevant_tables"],
            "统计每个部门的销售总额",
            dialect="mysql",
            max_chars=400,
            protected_tables=protected,
            protected_columns=protected_columns,
        )
        prompt_names = {table["name"] for table in prompt_tables}

        # Assert 3：桥接表在 Prompt 裁剪后仍然保留，JOIN 字段未被裁掉
        assert "employees" in prompt_names
        employees = next(table for table in prompt_tables if table["name"] == "employees")
        employee_columns = {column["name"] for column in employees["columns"]}
        assert {"id", "department_id"} <= employee_columns

        # Act：SQL 幻觉校验（桥接表不再是幻觉）
        from src.graph.nodes.generate_sql import _check_table_hallucination

        sql = (
            "SELECT d.dept_name, SUM(o.amount) AS total_amount "
            "FROM departments d "
            "JOIN employees e ON e.department_id = d.id "
            "JOIN orders o ON o.employee_id = e.id "
            "GROUP BY d.dept_name"
        )
        hallucination = _check_table_hallucination(sql, result["relevant_tables"], "mysql")

        # Assert 4：三表 JOIN SQL 通过校验
        assert hallucination is None or not hallucination

    # 验证 baseline 模式下同链路行为保持兼容：无 JOIN 路径、全量回退。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_baseline_chain_compatibility(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_fetch(monkeypatch, "baseline")
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        monkeypatch.setattr(retrieve_module, "_load_knowledge_context", AsyncMock(return_value=""))
        state: dict[str, Any] = {
            "datasource": "ecommerce",
            "user_query": "统计每个部门的销售总额",
            "tenant_id": 1,
            "user_id": 1,
            "user_role": "tenant_user",
            "intent": "aggregation",
            "session_id": "chain-2",
            "retry_count": 0,
        }

        # Act
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert：baseline 全量回退（40 张表），无 JOIN 路径
        assert len(result["relevant_tables"]) == 40
        assert result["schema_join_paths"] == []


class TestFewShotPromptInjection:
    """覆盖任务 7 验收点：动态 Few-shot 示例真实进入 SQL 生成 Prompt。"""

    # 验证 full 模式下 retrieve_schema 产出的示例被 grounding 段完整渲染。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_few_shot_examples_enter_grounding_prompt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange：模拟动态 Few-shot 检索结果（已脱敏参数化）
        import src.graph.nodes.retrieve_schema as retrieve_module
        from src.graph.nodes.retrieve_schema import KnowledgeContext

        _patch_schema_fetch(monkeypatch, "full")
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        monkeypatch.setattr(
            retrieve_module,
            "_load_knowledge_context",
            AsyncMock(return_value=KnowledgeContext("GMV 口径", [])),
        )

        class _FakeMemoryStore:
            async def search(self, query, memory_type=None, top_k=5, *, identity=None):
                return [
                    SimpleNamespace(
                        id="tpl-real-1",
                        payload={
                            "question": "统计各部门销售",
                            "sql": "SELECT d.dept_name, sum(o.amount) FROM departments d JOIN orders o ON o.dept_id = d.id GROUP BY d.dept_name",
                            "dialect": "clickhouse",
                        },
                        confidence=0.9,
                        content="",
                    )
                ]

        import src.memory.long_term_store as memory_module

        async def _fake_memory_store():
            return _FakeMemoryStore()

        monkeypatch.setattr(memory_module, "get_long_term_memory_store", _fake_memory_store)
        # 节点按全局配置判断 full 模式：测试注入 fake settings。
        import src.config as config_module

        monkeypatch.setattr(
            config_module, "get_settings", lambda: SimpleNamespace(retrieval_mode="full")
        )
        state: dict[str, Any] = {
            "datasource": "ecommerce",
            "user_query": "统计每个部门的销售总额",
            "tenant_id": 1,
            "user_id": 1,
            "user_role": "tenant_user",
            "intent": "aggregation",
            "session_id": "chain-3",
            "retry_count": 0,
        }

        # Act：retrieve_schema 节点（full 模式动态 Few-shot）
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：state.few_shot_examples 携带检索到的模板（非空、已脱敏）
        few_shot = result["few_shot_examples"]
        assert few_shot and few_shot[0]["template_id"] == "tpl-real-1"

        # Act：generate_sql grounding 组装（真实渲染路径）
        from src.graph.nodes.generate_sql import build_sql_grounding_context

        grounding = build_sql_grounding_context(
            {**state, **result}, prompt_tables=result["relevant_tables"]
        )

        # Assert 2：Few-shot 真实进入 SQL 生成 Prompt 的「已验证 SQL 示例」段
        assert "### 已验证 SQL 示例" in grounding
        assert "统计各部门销售" in grounding
        assert "GROUP BY" in grounding
