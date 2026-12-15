"""上下文组装器单元测试（spec/62 §8）：优先级选择、枚举过滤与边界截断。"""

from __future__ import annotations

from src.knowledge.context_assembler import (
    ContextAssembler,
    boundary_truncate_list,
    filter_enum_dictionary,
)
from src.knowledge.retrieval_contracts import (
    ContextBudgetConfig,
    RetrievalCandidate,
    SchemaJoinEdge,
    SchemaJoinPath,
)


class TestBoundaryTruncate:
    """覆盖条目边界截断：不腰斩条目内容。"""

    # 验证预算足够时全部保留。
    # Args: 无。
    # Returns: 无。
    def test_all_kept_within_budget(self) -> None:
        # Arrange
        items = ["短条目", "另一个条目"]
        # Act
        kept, dropped = boundary_truncate_list(items, 1000)
        # Assert
        assert kept == items
        assert dropped == 0

    # 验证预算不足时按完整条目截断，不产生半个条目。
    # Args: 无。
    # Returns: 无。
    def test_truncates_at_item_boundary(self) -> None:
        # Arrange
        items = ["a" * 50, "b" * 50, "c" * 50]
        # Act
        kept, dropped = boundary_truncate_list(items, 110)
        # Assert
        assert len(kept) == 2
        assert dropped == 1
        assert all(len(item) == 50 for item in kept)

    # 验证零预算只保留首条（保证最少可用上下文）。
    # Args: 无。
    # Returns: 无。
    def test_zero_budget_keeps_first_item(self) -> None:
        # Arrange
        items = ["x", "y"]
        # Act
        kept, dropped = boundary_truncate_list(items, 0)
        # Assert
        assert kept == ["x"]
        assert dropped == 1


class TestEnumFiltering:
    """覆盖枚举字典过滤：候选表过滤、Schema 行去重与预算截断。"""

    # 验证无关表的枚举被剔除。
    # Args: 无。
    # Returns: 无。
    def test_filters_unrelated_tables(self) -> None:
        # Arrange
        enum_dictionary = {
            "orders.pay_status": ["已支付", "未支付"],
            "devices.device_status": ["在线", "离线"],
        }
        # Act
        filtered, dropped = filter_enum_dictionary(
            enum_dictionary, selected_tables={"orders"}, budget_chars=2000
        )
        # Assert
        assert "orders.pay_status" in filtered
        assert "devices.device_status" not in filtered
        assert "devices.device_status" in dropped

    # 验证 Schema 行内已渲染的枚举被去重。
    # Args: 无。
    # Returns: 无。
    def test_dedupes_schema_rendered_keys(self) -> None:
        # Arrange
        enum_dictionary = {"orders.pay_status": ["已支付", "未支付"]}
        # Act
        filtered, dropped = filter_enum_dictionary(
            enum_dictionary,
            selected_tables={"orders"},
            schema_rendered_keys={"orders.pay_status"},
            budget_chars=2000,
        )
        # Assert
        assert filtered == {}
        assert dropped == ["orders.pay_status"]

    # 验证大小写归一匹配表名。
    # Args: 无。
    # Returns: 无。
    def test_table_name_case_insensitive(self) -> None:
        # Arrange
        enum_dictionary = {"Orders.Pay_Status": ["PAID"]}
        # Act
        filtered, _dropped = filter_enum_dictionary(
            enum_dictionary, selected_tables={"ORDERS"}, budget_chars=2000
        )
        # Assert
        assert "Orders.Pay_Status" in filtered


class TestContextAssembler:
    """覆盖分类型上下文选择：优先级、完整候选移除与 JOIN 保护表。"""

    # 构造候选。
    # Args: resource_id/type/content/final 分数。
    # Returns: 候选对象。
    @staticmethod
    def _candidate(resource_id: str, resource_type: str, content: str, score: float) -> RetrievalCandidate:
        return RetrievalCandidate(
            resource_id=resource_id,
            resource_type=resource_type,  # type: ignore[arg-type]
            title=resource_id,
            content=content,
            rrf_score=score,
            final_score=score,
        )

    # 验证预算不足时按优先级移除完整候选（P2 先被移除，P0 保留）。
    # Args: 无。
    # Returns: 无。
    def test_priority_based_removal(self) -> None:
        # Arrange
        assembler = ContextAssembler(
            ContextBudgetConfig(schema_chars=60000, grounding_chars=500, few_shot_chars=0, enum_chars=0)
        )
        candidates = [
            self._candidate("metric-gmv", "metric", "GMV 定义" * 10, 0.9),
            self._candidate("kb-supplement", "knowledge", "补充知识" * 120, 0.5),
        ]
        # Act
        result = assembler.select_context(candidates)
        # Assert：metric(P0) 保留，knowledge(P2) 被完整移除
        selected_ids = [item.resource_id for item in result.selected]
        assert "metric-gmv" in selected_ids
        assert "kb-supplement" not in selected_ids
        assert any(dropped.resource_id == "kb-supplement" for dropped in result.dropped)

    # 验证 few-shot 按条目边界注入且重复 SQL 被去重。
    # Args: 无。
    # Returns: 无。
    def test_few_shot_boundary_and_dedup(self) -> None:
        # Arrange
        assembler = ContextAssembler(
            ContextBudgetConfig(schema_chars=60000, grounding_chars=5000, few_shot_chars=200, enum_chars=0)
        )
        few_shot = [
            {"question": "查订单", "sql": "SELECT 1 FROM orders", "template_id": "tpl-1"},
            {"question": "查订单重复", "sql": "SELECT 1 FROM orders", "template_id": "tpl-2"},
            {"question": "长示例" * 100, "sql": "SELECT 2 FROM orders WHERE " + "x" * 300, "template_id": "tpl-3"},
        ]
        # Act
        result = assembler.select_context([], few_shot=few_shot)
        # Assert：tpl-1 保留，tpl-2 重复剔除，tpl-3 超预算剔除
        kept_ids = [item["template_id"] for item in result.few_shot_examples]
        assert kept_ids == ["tpl-1"]
        drop_reasons = {dropped.resource_id: dropped.reason for dropped in result.dropped}
        assert drop_reasons.get("tpl-2") == "duplicate_sql"
        assert drop_reasons.get("tpl-3") == "budget_exceeded"

    # 验证表候选的 JOIN 路径输出为保护表集合。
    # Args: 无。
    # Returns: 无。
    def test_join_path_tables_marked_protected(self) -> None:
        # Arrange
        assembler = ContextAssembler(ContextBudgetConfig())
        path = SchemaJoinPath(
            tables=["departments", "employees", "orders"],
            edges=[
                SchemaJoinEdge(from_table="departments", from_column="id", to_table="employees", to_column="department_id"),
                SchemaJoinEdge(from_table="employees", from_column="id", to_table="orders", to_column="employee_id"),
            ],
            score=0.8,
        )
        bridge = RetrievalCandidate(
            resource_id="graph:employees",
            resource_type="table",
            title="employees",
            content="员工表",
            rrf_score=0.5,
            join_paths=[path],
        )
        # Act
        result = assembler.select_context([bridge])
        # Assert
        assert set(result.protected_tables) == {"departments", "employees", "orders"}
