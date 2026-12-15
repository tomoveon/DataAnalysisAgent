"""JOIN 路径保护与上下文组装集成测试（spec/62 任务 5/8）。

验证：混合检索补全的桥接表与 JOIN 字段在 Prompt 裁剪后仍然保留；
预算不足时优先牺牲非路径表；枚举字典按最终 Prompt 表过滤去重。
"""

from __future__ import annotations

import pytest

from src.graph.nodes.generate_sql import (
    _fit_prompt_tables_budget,
    _join_path_protections,
    build_sql_grounding_context,
    select_prompt_tables,
)


# 构造表结构字典。
# Args: name/描述/列定义/行数估计。
# Returns: 表字典。
def _table(name: str, description: str, columns: list[dict], relations: list[dict] | None = None) -> dict:
    return {
        "name": name,
        "description": description,
        "columns": columns,
        "relations": relations or [],
        "row_count_estimate": 100,
    }


class TestJoinPathProtections:
    """覆盖 JOIN 路径 → 保护集合提取。"""

    # 验证路径表与两端字段被完整提取。
    # Args: 无。
    # Returns: 无。
    def test_extracts_tables_and_columns(self) -> None:
        # Arrange
        join_paths = [
            {
                "tables": ["departments", "employees", "orders"],
                "edges": [
                    {"from_table": "departments", "from_column": "id", "to_table": "employees", "to_column": "department_id"},
                    {"from_table": "employees", "from_column": "id", "to_table": "orders", "to_column": "employee_id"},
                ],
                "incomplete": False,
                "missing_tables": [],
            }
        ]
        tables = [
            _table("departments", "部门", []),
            _table("employees", "员工", []),
            _table("orders", "订单", []),
        ]
        # Act
        protected, columns, gap = _join_path_protections(join_paths, tables)
        # Assert
        assert protected == {"departments", "orders", "employees"}
        assert columns["departments"] == {"id"}
        assert columns["employees"] == {"department_id", "id"}
        assert gap == ""

    # 验证 incomplete 路径生成缺口说明。
    # Args: 无。
    # Returns: 无。
    def test_incomplete_path_yields_gap_note(self) -> None:
        # Arrange
        join_paths = [
            {
                "tables": ["orders", "regions"],
                "edges": [],
                "incomplete": True,
                "missing_tables": ["regions"],
            }
        ]
        # Act
        _protected, _columns, gap = _join_path_protections(join_paths, [_table("orders", "订单", [])])
        # Assert
        assert "regions" in gap

    # 验证路径中不在授权 Schema 的表不进保护集合（越权防线）。
    # Args: 无。
    # Returns: 无。
    def test_unknown_tables_not_protected(self) -> None:
        # Arrange
        join_paths = [{"tables": ["orders", "secret_table"], "edges": [], "incomplete": False}]
        # Act
        protected, _columns, _gap = _join_path_protections(join_paths, [_table("orders", "订单", [])])
        # Assert
        assert protected == {"orders"}
        assert "secret_table" not in protected


class TestSelectPromptTablesProtection:
    """覆盖预算裁剪时桥接表保护。"""

    # 构造超小预算场景的表集合。
    # Args: 无。
    # Returns: (departments, employees, orders) 表列表。
    @staticmethod
    def _org_tables() -> list[dict]:
        return [
            _table("departments", "部门表", [{"name": "id", "type": "INT"}, {"name": "dept_name", "type": "VARCHAR"}]),
            _table(
                "employees",
                "员工表",
                [{"name": "id", "type": "INT"}, {"name": "department_id", "type": "INT"}, {"name": "emp_name", "type": "VARCHAR"}],
            ),
            _table(
                "orders",
                "订单表",
                [{"name": "id", "type": "INT"}, {"name": "employee_id", "type": "INT"}, {"name": "amount", "type": "DECIMAL"}],
            ),
        ]

    # 验证预算充足时全部保留。
    # Args: 无。
    # Returns: 无。
    def test_all_kept_with_large_budget(self) -> None:
        # Arrange
        tables = self._org_tables()
        # Act
        selected = select_prompt_tables(
            tables, "统计每个部门的销售总额", dialect="mysql", max_chars=60000
        )
        # Assert
        names = {table["name"] for table in selected}
        assert {"departments", "employees", "orders"} <= names

    # 验证预算不足时保护表不被裁掉、非保护表先被牺牲。
    # Args: 无。
    # Returns: 无。
    def test_protected_tables_survive_tiny_budget(self) -> None:
        # Arrange
        tables = self._org_tables()
        protected = {"departments", "orders"}
        protected_columns = {"departments": {"id"}, "employees": {"id", "department_id"}}
        # Act：极小预算迫使裁剪
        selected = select_prompt_tables(
            tables,
            "统计每个部门的销售总额",
            dialect="mysql",
            max_chars=250,
            protected_tables=protected,
            protected_columns=protected_columns,
        )
        names = {table["name"] for table in selected}
        # Assert：departments/orders 至少其一在（保护生效），employees 的 JOIN 列保留
        assert "departments" in names and "orders" in names
        employees = next((table for table in selected if table["name"] == "employees"), None)
        if employees is not None:
            column_names = {column["name"] for column in employees["columns"]}
            assert {"id", "department_id"} <= column_names

    # 验证无保护集合时行为与旧契约一致（回归守线）。
    # Args: 无。
    # Returns: 无。
    def test_baseline_behavior_unchanged(self) -> None:
        # Arrange
        tables = self._org_tables()
        # Act
        selected = select_prompt_tables(tables, "订单金额", dialect="mysql", max_chars=60000)
        # Assert
        assert selected
        assert all(isinstance(table, dict) for table in selected)

    # 验证 _fit_prompt_tables_budget 尾部裁剪跳过保护表。
    # Args: 无。
    # Returns: 无。
    def test_fit_budget_skips_protected(self) -> None:
        # Arrange
        tables = self._org_tables()
        # Act：预算只够两张表，orders 是路径必需
        selected = _fit_prompt_tables_budget(
            tables, "mysql", 150, protected_tables={"orders"}
        )
        names = [table["name"] for table in selected]
        # Assert：尾部非保护表被裁，orders 保留
        assert "orders" in names
        assert len(selected) < len(tables)


class TestGroundingEnumFiltering:
    """覆盖 grounding 枚举过滤与 JOIN 缺口注入。"""

    # 构造最小 state。
    # Args: 覆盖字段。
    # Returns: state 字典。
    @staticmethod
    def _state(**overrides: object) -> dict:
        from src.graph.context import build_request_context, build_routing_context

        state: dict = {
            "user_query": "统计每个部门的销售总额",
            "datasource": "ecommerce",
            "tenant_id": 1,
            "user_id": 1,
            "user_role": "tenant_user",
            "intent": "aggregation",
            "session_id": "s-1",
            "retry_count": 0,
        }
        state.update(overrides)
        contexts = build_routing_context(state)
        state["routing_context"] = contexts.model_dump()
        state["request_context"] = build_request_context(state).model_dump()
        return state

    # 验证 baseline 模式下枚举字典原样注入（回归守线）。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    def test_baseline_enum_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        from src.config import get_settings

        monkeypatch.setattr(
            type(get_settings()),
            "retrieval_mode",
            property(lambda self: "baseline"),
            raising=False,
        )
        state = self._state(enum_dictionary={"devices.device_status": ["在线", "离线"]})
        # Act
        grounding = build_sql_grounding_context(state, prompt_tables=[_table("orders", "订单", [])])
        # Assert：baseline 不过滤
        assert "devices.device_status" in grounding

    # 验证 hybrid 模式下无关表枚举被过滤。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    def test_hybrid_enum_filtered_by_prompt_tables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        from src.config import get_settings

        monkeypatch.setattr(
            type(get_settings()),
            "retrieval_mode",
            property(lambda self: "hybrid_rrf"),
            raising=False,
        )
        state = self._state(
            enum_dictionary={
                "orders.pay_status": ["已支付", "未支付"],
                "devices.device_status": ["在线", "离线"],
            }
        )
        prompt_tables = [
            _table(
                "orders",
                "订单表",
                [{"name": "id", "type": "INT"}],
            )
        ]
        # Act
        grounding = build_sql_grounding_context(state, prompt_tables=prompt_tables)
        # Assert
        assert "orders.pay_status" in grounding
        assert "devices.device_status" not in grounding
