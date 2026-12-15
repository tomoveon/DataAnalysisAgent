"""SchemaGraph 关联图测试 — 覆盖构图、字段映射回退与有界多跳 JOIN 路径补全。

对应功能：src/knowledge/schema_graph.py（spec/62 §5 Schema Graph 多跳补全）。
"""

from __future__ import annotations

from src.datasource.schema_snapshot import ColumnInfo, SchemaSnapshot, TableRelation, TableSchema
from src.knowledge.retrieval_contracts import GraphConfig
from src.knowledge.schema_graph import SchemaGraph

# ---- helpers ----


def _fk(
    target: str,
    key: str,
    target_column: str = "id",
    source: str = "foreign_key",
    confidence: float = 1.0,
    relation_type: str = "many_to_one",
) -> TableRelation:
    """构造一条 FK 关系（默认目标列 id、真实外键、满置信度）。"""
    return TableRelation(
        target_table=target,
        join_key=key,
        relation_type=relation_type,
        target_column=target_column,
        source=source,
        confidence=confidence,
    )


def _table(name: str, relations: list[TableRelation] | None = None,
           columns: tuple[str, ...] = ("id",)) -> TableSchema:
    """构造最小 TableSchema。"""
    return TableSchema(
        name=name,
        columns=[ColumnInfo(name=c, type="int") for c in columns],
        relations=list(relations or []),
    )


def _standard_tables() -> dict[str, TableSchema]:
    """经典电商库拓扑：departments ← employees ← orders → customers / order_items → products。"""
    return {
        "departments": _table("departments"),
        "employees": _table("employees", relations=[_fk("departments", "department_id")]),
        "orders": _table("orders", relations=[
            _fk("employees", "employee_id"),
            _fk("customers", "customer_id"),
        ]),
        "customers": _table("customers"),
        "order_items": _table("order_items", relations=[
            _fk("orders", "order_id"),
            _fk("products", "product_id"),
        ]),
        "products": _table("products"),
        "audit_log": _table("audit_log"),  # 无任何关联的孤立表
    }


# ================================================================
# TestSchemaGraph — 构图与邻接查询
# ================================================================


class TestSchemaGraph:
    """覆盖 SchemaGraph.build / neighbors 的构图行为（功能编号：62 §5 图构建）。"""

    def test_build_registers_fk_edges_with_column_mapping(self):
        """正常路径：真实 FK 边建图且保留字段映射，邻居查询覆盖出边+入边。"""
        graph = SchemaGraph.build(_standard_tables())

        # orders 出边（employees/customers）+ 入边（order_items 引用 orders）；
        # departments 入边：employees
        assert graph.neighbors("orders") == ["customers", "employees", "order_items"]
        assert graph.neighbors("departments") == ["employees"]
        assert graph.neighbors("order_items") == ["orders", "products"]
        # 未知表返回空列表
        assert graph.neighbors("not_a_table") == []

    def test_casefold_consistency_keeps_original_case(self):
        """正常路径：表名 casefold 建图，但邻居与路径输出保留原始大小写。"""
        tables = {
            "Departments": _table("Departments"),
            "Employees": _table("Employees", relations=[_fk("departments", "department_id")]),
            "Orders": _table("Orders", relations=[_fk("employees", "employee_id")]),
        }
        graph = SchemaGraph.build(tables)

        # 任意大小写查询都命中同一节点；邻居输出原始写法
        assert graph.neighbors("DEPARTMENTS") == ["Employees"]
        assert graph.neighbors("employees") == ["Departments", "Orders"]

        paths = graph.find_join_paths(["DEPARTMENTS", "orders"])
        assert len(paths) == 1
        assert paths[0].tables == ["Departments", "Employees", "Orders"]
        # 边两端表名都保留原始大小写（employees→departments 的 FK 朝向不变）
        assert paths[0].edges[0].from_table == "Employees"
        assert paths[0].edges[0].to_table == "Departments"

    def test_missing_target_column_falls_back_and_marks_incomplete(self):
        """边界条件：target_column 缺失（旧数据只有 join_key 单列）时 to_column 回退空串，
        且整条路径标记 incomplete，required_join_columns 跳过空列。"""
        tables = {
            "departments": _table("departments"),
            "employees": _table("employees", relations=[
                TableRelation(
                    target_table="departments", join_key="department_id",
                    relation_type="many_to_one",
                    # 旧数据形态：目标列缺失
                ),
            ]),
        }
        graph = SchemaGraph.build(tables)

        paths = graph.find_join_paths(["employees", "departments"])
        assert len(paths) == 1
        path = paths[0]
        assert path.edges[0].to_column == ""
        assert path.incomplete is True
        assert path.missing_tables == []  # 表是连通的，缺口在列上
        # (departments, "") 无法保护具体列，被跳过；本表侧列正常保留
        assert SchemaGraph.required_join_columns(path) == [
            ("employees", "department_id"),
        ]

    def test_extra_relations_merged_with_business_source(self):
        """正常路径：extra_relations 补充业务关系边（带来源表名二元组），可参与寻路。"""
        tables = _standard_tables()
        tables["headcounts"] = _table("headcounts", columns=("id", "department_id"))
        extra = [
            (
                "departments",
                TableRelation(
                    target_table="headcounts", join_key="id", relation_type="one_to_many",
                    target_column="department_id", source="business_relation", confidence=0.8,
                ),
            ),
        ]
        graph = SchemaGraph.build(tables, extra_relations=extra)

        assert graph.neighbors("departments") == ["employees", "headcounts"]
        paths = graph.find_join_paths(["departments", "headcounts"])
        assert len(paths) == 1
        edge = paths[0].edges[0]
        assert edge.source == "business_relation"
        assert edge.confidence == 0.8
        assert (edge.from_table, edge.from_column) == ("departments", "id")
        assert (edge.to_table, edge.to_column) == ("headcounts", "department_id")

    def test_extra_relations_accepts_mapping_form(self):
        """边界条件：extra_relations 也接受 Mapping[表名, relations] 形态。"""
        tables = _standard_tables()
        tables["headcounts"] = _table("headcounts", columns=("id", "department_id"))
        graph = SchemaGraph.build(tables, extra_relations={
            "departments": [
                TableRelation(
                    target_table="headcounts", join_key="id", relation_type="one_to_many",
                    target_column="department_id", source="business_relation", confidence=0.8,
                ),
            ],
        })
        assert graph.neighbors("departments") == ["employees", "headcounts"]

    def test_bare_extra_relation_without_source_table_is_skipped(self):
        """错误路径：裸 TableRelation 缺少来源表名无法定位边，跳过且不崩溃。"""
        tables = _standard_tables()
        tables["headcounts"] = _table("headcounts", columns=("id", "department_id"))
        bare = TableRelation(
            target_table="headcounts", join_key="id", relation_type="one_to_many",
            target_column="department_id", source="business_relation", confidence=0.8,
        )
        graph = SchemaGraph.build(tables, extra_relations=[bare])

        assert graph.neighbors("departments") == ["employees"]
        paths = graph.find_join_paths(["departments", "headcounts"])
        assert len(paths) == 1
        assert paths[0].incomplete is True
        assert paths[0].missing_tables == ["headcounts"]

    def test_edge_target_outside_snapshot_is_not_built(self):
        """安全边界：关联目标不在传入快照内则不建边，寻路永远无越权可达。"""
        tables = _standard_tables()
        tables["orders"].relations.append(_fk("payment_accounts", "pay_id"))

        graph = SchemaGraph.build(tables)
        assert "payment_accounts" not in graph.neighbors("orders")

        paths = graph.find_join_paths(["orders", "payment_accounts"])
        assert len(paths) == 1
        assert paths[0].incomplete is True
        assert paths[0].missing_tables == ["payment_accounts"]
        assert paths[0].edges == []

    def test_duplicate_relation_keeps_strongest_evidence(self):
        """正常路径：同一对列的重复关系去重，保留证据更强（confidence 更高）的一条。"""
        tables = {
            "orders": _table("orders", relations=[
                _fk("customers", "customer_id", confidence=0.5),
                _fk("customers", "customer_id", confidence=1.0),
            ]),
            "customers": _table("customers"),
        }
        graph = SchemaGraph.build(tables)

        paths = graph.find_join_paths(["orders", "customers"])
        assert len(paths) == 1  # 去重后同一对表只剩一条候选路径
        assert paths[0].edges[0].confidence == 1.0
        assert abs(paths[0].score - 1.0) < 1e-9


# ================================================================
# TestJoinPaths — find_join_paths 与 required_join_columns
# ================================================================


class TestJoinPaths:
    """覆盖有界 BFS 寻路、桥接补全、预算约束与缺口标记（功能编号：62 §5 寻路）。"""

    def test_two_hop_bridge_completes_missing_seed(self):
        """正常路径：seeds={departments, orders} 经 employees 两跳桥接，中间表进补全集合。"""
        graph = SchemaGraph.build(_standard_tables())

        paths = graph.find_join_paths(["departments", "orders"])
        assert len(paths) == 1
        path = paths[0]
        assert path.tables == ["departments", "employees", "orders"]
        assert path.hops == 2
        assert path.incomplete is False
        assert path.missing_tables == []
        # 得分 = Π置信度(1.0) / 跳数(2) = 0.5
        assert abs(path.score - 0.5) < 1e-9
        # 边朝向保持 FK 语义（from 引用 to），与路径方向无关
        assert (path.edges[0].from_table, path.edges[0].to_table) == ("employees", "departments")
        assert (path.edges[1].from_table, path.edges[1].to_table) == ("orders", "employees")

    def test_three_hop_path_within_default_max_hops(self):
        """正常路径：默认 max_hops=3 内支持三跳关联 departments→employees→orders→order_items。"""
        graph = SchemaGraph.build(_standard_tables())

        paths = graph.find_join_paths(["departments", "order_items"])
        assert len(paths) == 1
        assert paths[0].tables == ["departments", "employees", "orders", "order_items"]
        assert paths[0].hops == 3
        assert abs(paths[0].score - (1.0 / 3)) < 1e-9

    def test_cycle_graph_terminates_without_divergence(self):
        """边界条件：环路图 A→B→C→A 下寻路有限终止，任何路径不含重复表。"""
        cycle = {
            "a": _table("a", relations=[_fk("b", "a_id")]),
            "b": _table("b", relations=[_fk("c", "b_id")]),
            "c": _table("c", relations=[_fk("a", "c_id")]),
        }
        graph = SchemaGraph.build(cycle)

        paths = graph.find_join_paths(["a", "b", "c"])
        # 三对种子各自 1 跳直连（入边可反向行走），不因环路发散
        assert len(paths) == 3
        for path in paths:
            assert path.hops == 1
            assert len(set(path.tables)) == len(path.tables)

    def test_unreachable_seed_yields_incomplete_path_with_missing_tables(self):
        """错误路径：孤立种子无法连接时输出 incomplete=True + missing_tables，不静默丢弃。"""
        graph = SchemaGraph.build(_standard_tables())

        paths = graph.find_join_paths(["orders", "audit_log"], relevant_score={"orders": 2.0})
        assert len(paths) == 1
        path = paths[0]
        assert path.incomplete is True
        assert path.missing_tables == ["audit_log"]
        assert path.tables == ["orders", "audit_log"]
        assert path.edges == []

    def test_max_hops_one_blocks_two_hop_bridge(self):
        """边界条件：max_hops=1 时跨两跳种子无路径，转为显式缺口。"""
        graph = SchemaGraph.build(_standard_tables())
        config = GraphConfig(max_hops=1)

        paths = graph.find_join_paths(["departments", "orders"], config=config)
        assert len(paths) == 1
        assert paths[0].incomplete is True
        assert paths[0].missing_tables == ["orders"]
        assert paths[0].edges == []

    def test_fk_candidates_rank_above_name_inference(self):
        """正常路径：多候选路径按得分排序，真实 FK 优于低置信 name_inference（乘惩罚系数）。"""
        tables = {
            "orders": _table("orders", relations=[
                _fk("customers", "customer_id"),  # 真实外键，confidence=1.0
                TableRelation(
                    target_table="customers", join_key="cust_ref", relation_type="many_to_one",
                    target_column="ref_id", source="name_inference", confidence=0.3,
                ),
            ]),
            "customers": _table("customers"),
        }
        graph = SchemaGraph.build(tables)

        paths = graph.find_join_paths(["orders", "customers"])
        assert len(paths) == 2
        assert paths[0].edges[0].source == "foreign_key"
        assert abs(paths[0].score - 1.0) < 1e-9
        # name_inference 边：0.3 × penalty(0.4) = 0.12，排在 FK 之后
        assert paths[1].edges[0].source == "name_inference"
        assert abs(paths[1].score - 0.12) < 1e-9
        assert paths[0].score > paths[1].score

    def test_max_expanded_tables_constraint(self):
        """边界条件：扩展新表总数受 max_expanded_tables 约束，超预算路径被放弃，
        对应种子转为显式缺口。"""
        graph = SchemaGraph.build(_standard_tables())
        config = GraphConfig(max_expanded_tables=1)

        paths = graph.find_join_paths(
            ["customers", "departments", "order_items"], config=config,
        )
        # 只有 customers→orders→order_items（引入 1 张新表 orders）被保留
        complete = [p for p in paths if not p.incomplete]
        assert len(complete) == 1
        assert complete[0].tables == ["customers", "orders", "order_items"]
        # departments 需要额外引入 employees（超预算），转为缺口路径
        incomplete = [p for p in paths if p.incomplete]
        assert len(incomplete) == 1
        assert incomplete[0].missing_tables == ["departments"]
        assert incomplete[0].tables == ["customers", "departments"]
        # 全部输出中都不出现超预算的扩展表
        assert all("employees" not in p.tables for p in paths)

    def test_equal_scores_sorted_by_tables_tuple(self):
        """正常路径：同分路径按 tables 元组字典序稳定排序。"""
        graph = SchemaGraph.build(_standard_tables())

        paths = graph.find_join_paths(["customers", "orders", "employees"])
        # 两条 1 跳路径得分同为 1.0，按元组字典序：customers-orders 在 employees-orders 前
        assert [list(p.tables) for p in paths][:2] == [
            ["customers", "orders"],
            ["employees", "orders"],
        ]
        assert paths[0].score == paths[1].score
        # 2 跳路径得分更低排最后
        assert paths[2].tables == ["customers", "orders", "employees"]
        assert abs(paths[2].score - 0.5) < 1e-9

    def test_relevant_score_lifts_path_ranking(self):
        """正常路径：种子表 relevant_score（RRF 分）均值叠加进路径得分参与排序。"""
        graph = SchemaGraph.build(_standard_tables())

        plain = graph.find_join_paths(["departments", "orders"])
        boosted = graph.find_join_paths(
            ["departments", "orders"], relevant_score={"departments": 3.0, "orders": 1.0},
        )
        assert abs(boosted[0].score - plain[0].score - 2.0) < 1e-9  # 均值 2.0 叠加

    def test_required_join_columns_cover_both_ends(self):
        """正常路径：required_join_columns 按边顺序展开两端 (表, 列) 并去重，供 Prompt 裁剪保护。"""
        graph = SchemaGraph.build(_standard_tables())

        paths = graph.find_join_paths(["departments", "orders"])
        columns = SchemaGraph.required_join_columns(paths[0])
        assert columns == [
            ("employees", "department_id"),
            ("departments", "id"),
            ("orders", "employee_id"),
            ("employees", "id"),
        ]

    def test_single_or_empty_seeds_return_empty(self):
        """边界条件：单种子 / 空种子 / 重复种子（去重后单表）都无需桥接，返回空列表。"""
        graph = SchemaGraph.build(_standard_tables())

        assert graph.find_join_paths([]) == []
        assert graph.find_join_paths(["orders"]) == []
        assert graph.find_join_paths(["orders", "ORDERS"]) == []
        assert graph.find_join_paths(["orders", "ORDERS", "customers"]) != []

    def test_snapshot_tables_feed_graph_via_mapping(self):
        """集成路径：SchemaSnapshot.tables 可直接转 dict 喂给 build 并完成寻路。"""
        snapshot = SchemaSnapshot(tables=list(_standard_tables().values()))
        graph = SchemaGraph.build({t.name: t for t in snapshot.tables})

        paths = graph.find_join_paths(["order_items", "customers"])
        assert len(paths) == 1
        # 寻路起点为字典序较小的种子（customers），路径表序列方向随之确定
        assert paths[0].tables == ["customers", "orders", "order_items"]
        assert paths[0].hops == 2
