"""FK 字段映射测试 — 覆盖内省回填 target_column/source/confidence 与快照合并保留新字段。

对应功能：spec/62 §5 TableRelation 字段扩展；回归边界：旧数据缺目标列时回退空串，
所有现有构造点（三方言 FK 查询、快照合并、三方参构造）零破坏。
"""

from __future__ import annotations

import asyncio

from src.datasource.config import DataSourceConfig
from src.datasource.introspection import introspect_foreign_keys
from src.datasource.schema_snapshot import SchemaSnapshot, TableRelation

# ---- helpers ----


def _ds(dialect: str) -> DataSourceConfig:
    """构造指定方言的测试数据源配置（与 test_introspection.py 保持一致）。"""
    return DataSourceConfig(
        name=f"test_{dialect}", dialect=dialect, mode="embedded",
        host="localhost", port=9000, database="test_db", username="test",
    )


def _exec(rows: list[dict]):
    """返回固定行数据的 mock executor（模拟方言 FK 查询结果）。"""
    async def _run(ds, sql, params):
        return rows
    return _run


_EMPTY = _exec([])


# ================================================================
# introspect_foreign_keys — target_column 各方言回填
# ================================================================


class TestFkTargetColumnBackfill:
    """覆盖各方言 FK 查询结果的 target_column 回填与回退语义（功能编号：62 §5）。"""

    def test_mysql_backfills_target_column(self):
        """正常路径：MySQL REFERENCED_COLUMN_NAME（别名 target_column）回填。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("mysql"), "orders", _exec([
            {"column_name": "user_id", "target_table": "users", "target_column": "id"},
        ])))
        assert len(fks) == 1
        rel = fks[0]
        assert (rel.target_table, rel.join_key, rel.target_column) == ("users", "user_id", "id")
        assert rel.relation_type == "many_to_one"
        assert rel.source == "foreign_key"
        assert rel.confidence == 1.0

    def test_postgres_backfills_target_column(self):
        """正常路径：PostgreSQL ccu.column_name（别名 target_column）回填。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("postgres"), "orders", _exec([
            {"column_name": "customer_id", "target_table": "customers", "target_column": "id"},
        ])))
        assert len(fks) == 1
        assert fks[0].target_column == "id"
        assert fks[0].join_key == "customer_id"
        assert fks[0].source == "foreign_key"
        assert fks[0].confidence == 1.0

    def test_mssql_backfills_target_column(self):
        """正常路径：MSSQL COL_NAME(referenced_object_id, referenced_column_id) 回填。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("mssql"), "orders", _exec([
            {"column_name": "customer_id", "target_table": "customers", "target_column": "id"},
        ])))
        assert len(fks) == 1
        assert fks[0].target_column == "id"
        assert fks[0].target_table == "customers"
        assert fks[0].relation_type == "many_to_one"

    def test_oracle_backfills_target_column(self):
        """正常路径：Oracle ALL_CONS_COLUMNS c_pkc.COLUMN_NAME（别名 target_column）回填。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("oracle"), "employees", _exec([
            {"column_name": "dept_no", "target_table": "departments", "target_column": "id"},
        ])))
        assert len(fks) == 1
        assert fks[0].target_column == "id"
        assert fks[0].join_key == "dept_no"
        assert fks[0].source == "foreign_key"

    def test_sqlite_pragma_maps_to_column(self):
        """正常路径：SQLite PRAGMA foreign_key_list 原生列名 to 映射为 target_column。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("sqlite"), "orders", _exec([
            {"table": "users", "from": "user_id", "to": "id"},
        ])))
        assert len(fks) == 1
        rel = fks[0]
        assert (rel.target_table, rel.join_key, rel.target_column) == ("users", "user_id", "id")
        assert rel.source == "foreign_key"
        assert rel.confidence == 1.0

    def test_sqlite_null_to_column_falls_back_to_empty(self):
        """边界条件：SQLite 隐式主键引用（to 为 NULL）时 target_column 回退空串。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("sqlite"), "orders", _exec([
            {"table": "users", "from": "user_id", "to": None},
        ])))
        assert fks[0].target_column == ""
        assert fks[0].join_key == "user_id"

    def test_missing_target_column_falls_back_to_empty(self):
        """边界条件：行数据缺 target_column 键（旧驱动形态）时回退空串，不抛异常。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("mysql"), "orders", _exec([
            {"column_name": "user_id", "target_table": "users"},
        ])))
        assert fks[0].target_column == ""
        # 回退语义下其余字段照常填充
        assert fks[0].target_table == "users"
        assert fks[0].join_key == "user_id"
        assert fks[0].relation_type == "many_to_one"

    def test_null_target_column_falls_back_to_empty(self):
        """边界条件：target_column 为 None 时回退空串。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("postgres"), "orders", _exec([
            {"column_name": "uid", "target_table": "users", "target_column": None},
        ])))
        assert fks[0].target_column == ""

    def test_clickhouse_still_returns_empty(self):
        """回归保护：ClickHouse 无外键概念，行为不变（返回空列表）。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("clickhouse"), "t", _EMPTY))
        assert fks == []

    def test_multiple_fk_rows_each_backfilled(self):
        """正常路径：多行外键逐行回填，字段一一对应。"""
        fks = asyncio.run(introspect_foreign_keys(_ds("mysql"), "posts", _exec([
            {"column_name": "author_id", "target_table": "users", "target_column": "id"},
            {"column_name": "cat_id", "target_table": "categories", "target_column": "cid"},
        ])))
        assert [(r.join_key, r.target_table, r.target_column) for r in fks] == [
            ("author_id", "users", "id"),
            ("cat_id", "categories", "cid"),
        ]


# ================================================================
# TableRelation 向后兼容与快照合并
# ================================================================


class TestTableRelationBackwardCompat:
    """覆盖 TableRelation 新字段的默认值语义与 SchemaSnapshot 合并保留（回归保护）。"""

    def test_legacy_three_arg_construction_uses_defaults(self):
        """兼容性：旧三方签名（target_table/join_key/relation_type）构造不破坏，
        新字段取回退默认值（目标列空串、真实外键、满置信度）。"""
        rel = TableRelation("users", "user_id", "many_to_one")
        assert rel.target_table == "users"
        assert rel.join_key == "user_id"
        assert rel.relation_type == "many_to_one"
        assert rel.target_column == ""
        assert rel.source == "foreign_key"
        assert rel.confidence == 1.0

    def test_snapshot_merge_preserves_new_relation_fields(self):
        """正常路径：同名表合并时 relations 追加，新字段（target_column/source/confidence）
        完整保留，不被合并逻辑丢弃或重置。"""
        from src.datasource.schema_snapshot import TableSchema

        rel_fk = TableRelation(
            target_table="users", join_key="user_id", relation_type="many_to_one",
            target_column="id", source="foreign_key", confidence=1.0,
        )
        rel_business = TableRelation(
            target_table="regions", join_key="region_code", relation_type="many_to_one",
            target_column="code", source="business_relation", confidence=0.9,
        )
        # 直接构造两个快照（避免依赖内省），orders 表各持有一条关系
        first = SchemaSnapshot(tables=[
            TableSchema(name="orders", relations=[rel_fk]),
        ])
        second = SchemaSnapshot(tables=[
            TableSchema(name="orders", relations=[rel_business]),
        ])

        merged = first.merge(second)
        orders = next(t for t in merged.tables if t.name == "orders")
        assert len(orders.relations) == 2
        assert orders.relations[0] is rel_fk
        assert orders.relations[1] is rel_business
        # 新字段逐项断言：合并后不丢 target_column / source / confidence
        assert orders.relations[0].target_column == "id"
        assert orders.relations[0].source == "foreign_key"
        assert orders.relations[0].confidence == 1.0
        assert orders.relations[1].target_column == "code"
        assert orders.relations[1].source == "business_relation"
        assert orders.relations[1].confidence == 0.9

    def test_merged_snapshot_feeds_schema_graph(self):
        """集成路径：合并后的快照转图后，业务关系边可参与寻路且保留字段映射。"""
        from src.datasource.schema_snapshot import TableSchema
        from src.knowledge.retrieval_contracts import SchemaJoinPath
        from src.knowledge.schema_graph import SchemaGraph

        first = SchemaSnapshot(tables=[
            TableSchema(name="orders", relations=[TableRelation(
                target_table="users", join_key="user_id", relation_type="many_to_one",
                target_column="id",
            )]),
        ])
        second = SchemaSnapshot(tables=[
            TableSchema(name="users"),
            TableSchema(name="regions"),
        ])
        merged = first.merge(second)
        extra = [
            ("orders", TableRelation(
                target_table="regions", join_key="region_code", relation_type="many_to_one",
                target_column="code", source="business_relation", confidence=0.9,
            )),
        ]
        graph = SchemaGraph.build({t.name: t for t in merged.tables}, extra_relations=extra)

        paths = graph.find_join_paths(["users", "regions"])
        assert len(paths) == 1
        assert isinstance(paths[0], SchemaJoinPath)
        # users↔regions 无直接路径，经 orders 桥接；寻路起点为字典序较小的 regions
        assert paths[0].tables == ["regions", "orders", "users"]
        # 边朝向保持声明方向：orders→regions 为业务关系，orders→users 为真实外键
        assert paths[0].edges[0].source == "business_relation"
        assert paths[0].edges[0].confidence == 0.9
        assert paths[0].edges[1].source == "foreign_key"
