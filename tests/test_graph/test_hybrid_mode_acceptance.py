"""Hybrid RAG 业务链路验收测试（spec/62 收尾验收 · 补缺场景）。

【真实 HTTP/SSE 验收边界说明】
本文件为「业务节点级」验收：真实 Schema 混合检索管线（BM25/Exact/Dense 多通道、
RRF 融合、Schema Graph 多跳补全、词面种子通道）、真实枚举字典加载与 grounding
组装、真实 SQL 幻觉校验（sqlglot AST）；LLM 一律用 AsyncMock 替身，不部署真实
服务、不调用远程模型。与线上真实服务的差距：
1. 未覆盖真实 uvicorn/HTTP 协议层（请求体解析、鉴权依赖注入的线上形态）——
   真实 FastAPI 路由 + SSE 分帧 + 依赖注入语义已由
   tests/test_memory/test_request_embedding_integration.py 以「真实路由 +
   工作流替身」覆盖，本文件位于其之下的业务节点层；
2. 未覆盖网关级 SSE 断连（代理缓冲、客户端半开连接、TLS 终止），仅在
   ASGI StreamingResponse 消费层验证过取消与清理语义；
3. 未覆盖多进程部署下的进程内 BM25 索引缓存一致性（每个 worker 独立构建）；
4. 未覆盖真实向量库（Chroma/Milvus）与真实嵌入模型（models/all-MiniLM-L6-v2）
   的延迟、批量与故障注入——向量库统一为确定性内存替身。

补缺场景（对照 test_hybrid_rag_full_chain / test_join_path_protection /
test_hybrid_mode_integration 查漏，已覆盖场景不重复）：
两表 JOIN、三跳桥接、中文业务词面种子、枚举字典过滤进 Prompt、知识库空语料、
向量后端不可用降级、越权表拦截、五种模式配置生效、三方言桥接全链路。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.datasource.schema_snapshot import ColumnInfo, SchemaSnapshot, TableRelation, TableSchema
from tests.test_graph.test_hybrid_rag_full_chain import _big_snapshot, _patch_schema_fetch


# 方法作用：构造 N 张与查询无关的填充表（快照必须超过 SchemaManager 筛选阈值 30 张）。
# Args: count - 填充表数量。
# Returns: 无关 TableSchema 列表。
def _misc_tables(count: int = 37) -> list[TableSchema]:
    return [
        TableSchema(
            f"misc_{index:02d}",
            description=f"无关表 {index}",
            columns=[ColumnInfo("id", "INT")],
        )
        for index in range(count)
    ]


# 方法作用：构造最小业务请求状态。
# Args: query - 用户问题；覆盖字段。
# Returns: 状态字典。
def _base_state(query: str, **overrides: object) -> dict[str, Any]:
    state: dict[str, Any] = {
        "datasource": "ecommerce",
        "user_query": query,
        "tenant_id": 1,
        "user_id": 1,
        "user_role": "tenant_user",
        "intent": "aggregation",
        "session_id": "acceptance-1",
        "retry_count": 0,
    }
    state.update(overrides)
    return state


# 方法作用：确定性向量库替身——空命中 / 枚举条目 / 检索故障三种形态可配。
# Args: enum_entries - 枚举知识条目（metadata 含 table_name/column_name/enum_values）；
#       search_error - search 是否抛后端故障；total - count() 返回的知识条目数。
# Returns: 无返回值。
class _AcceptanceVectorStore:
    """供验收场景复用的确定性向量库替身。"""

    # 方法作用：初始化替身行为配置。
    # Args: enum_entries - 枚举条目列表；search_error - 检索故障开关；total - 知识总数。
    # Returns: 无返回值。
    def __init__(
        self,
        *,
        enum_entries: list[dict[str, Any]] | None = None,
        search_error: bool = False,
        total: int = 3,
    ) -> None:
        self.enum_entries = list(enum_entries or [])
        self.search_error = search_error
        self.total = total
        self.search_calls = 0

    # 方法作用：返回稳定指纹。
    # Args: 无。
    # Returns: 指纹字符串。
    def embedding_fingerprint(self) -> str:
        return "acceptance-store"

    # 方法作用：无嵌入能力，返回 None 触发文本检索回退。
    # Args: text - 查询文本。
    # Returns: None。
    async def embed_query(self, text: str) -> list[float] | None:
        return None

    # 方法作用：返回知识条目总数。
    # Args: 无。
    # Returns: 预置总数。
    async def count(self) -> int:
        return self.total

    # 方法作用：语义检索替身——空命中或按配置抛后端故障。
    # Args: query - 查询文本；top_k - 数量上限；filters - 过滤条件；query_vector - 复用向量。
    # Returns: 空列表。
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[Any]:
        self.search_calls += 1
        if self.search_error:
            raise RuntimeError("向量检索后端不可用")
        return []

    # 方法作用：按过滤条件返回语料替身——枚举类别返回预置枚举条目，其余为空。
    # Args: filters - 过滤条件；limit - 数量上限。
    # Returns: 与 store.get_by_filter 同形的条目列表。
    async def get_by_filter(self, filters: dict[str, Any] | None = None, limit: int = 100) -> list[Any]:
        category = str((filters or {}).get("category", ""))
        matched = [
            item
            for item in self.enum_entries
            if str(item["metadata"].get("category", "")) == category
        ]
        return [
            SimpleNamespace(id=item["id"], content=item["content"], metadata=dict(item["metadata"]))
            for item in matched[: max(1, limit)]
        ]


# 方法作用：打桩 Schema 获取入口为真实混合筛选管线，并注入替身向量库。
# Args: monkeypatch - pytest 补丁工具；mode - 检索模式；snapshot - 授权快照；store - 向量库替身。
# Returns: 无（直接完成 monkeypatch）。
def _patch_schema_chain(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    snapshot: SchemaSnapshot,
    store: _AcceptanceVectorStore,
) -> None:
    import src.knowledge.retrieval as retrieval_module
    import src.knowledge.schema_manager as schema_manager_module

    manager = schema_manager_module.SchemaManager(datasource_cache=SimpleNamespace())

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

    import src.memory.vector_store as vector_store_module

    async def _fake_get_store() -> _AcceptanceVectorStore:
        return store

    monkeypatch.setattr(vector_store_module, "get_vector_store", _fake_get_store)


# 方法作用：打桩知识检索层的身份与租户策略边界（枚举字典加载需通过 ACL）。
# Args: monkeypatch - pytest 补丁工具。
# Returns: 无。
def _patch_knowledge_acl(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.api.auth as auth
    import src.knowledge.retrieval as retrieval_module

    monkeypatch.setattr(retrieval_module, "get_current_tenant_id", lambda: 7)
    monkeypatch.setattr(retrieval_module, "get_current_user_id", lambda: 71)
    monkeypatch.setattr(
        retrieval_module,
        "get_tenant_policy",
        lambda: SimpleNamespace(tenant_filter=lambda tenant_id, explicit=False: {"tenant_id": tenant_id}),
    )
    monkeypatch.setattr(auth, "get_current_role", lambda: "analyst")


# 方法作用：打桩 retrieve_schema 的知识上下文加载（保持知识段可控）。
# Args: monkeypatch - pytest 补丁工具；knowledge - 注入的知识文本（空串表示无命中）。
# Returns: 无。
def _patch_knowledge_context(monkeypatch: pytest.MonkeyPatch, knowledge: str = "") -> None:
    import src.graph.nodes.retrieve_schema as retrieve_module
    from src.graph.nodes.retrieve_schema import KnowledgeContext

    if knowledge:
        monkeypatch.setattr(
            retrieve_module,
            "_load_knowledge_context",
            AsyncMock(return_value=KnowledgeContext(knowledge, [])),
        )
    else:
        monkeypatch.setattr(retrieve_module, "_load_knowledge_context", AsyncMock(return_value=""))


class TestTwoTableJoinAcceptance:
    """补缺验收：两表直接 JOIN（无桥接表）全链路 + SQL AST 校验。"""

    # 方法作用：构造 customers↔orders 直连快照（含 37 张无关表）。
    # Args: 无。
    # Returns: SchemaSnapshot。
    @staticmethod
    def _snapshot() -> SchemaSnapshot:
        tables = _misc_tables()
        tables.append(
            TableSchema(
                "customers",
                description="客户维表",
                columns=[ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("customer_name", "VARCHAR", comment="客户名称")],
                relations=[TableRelation(target_table="orders", join_key="id", relation_type="one_to_many", target_column="customer_id")],
            )
        )
        tables.append(
            TableSchema(
                "orders",
                description="订单事实表",
                columns=[
                    ColumnInfo("id", "INT", is_primary_key=True),
                    ColumnInfo("customer_id", "INT"),
                    ColumnInfo("amount", "DECIMAL", comment="订单金额"),
                ],
                relations=[TableRelation(target_table="customers", join_key="customer_id", relation_type="many_to_one", target_column="id")],
            )
        )
        return SchemaSnapshot(tables)

    # 验证两表 JOIN：混合检索召回双表、JOIN 路径写回、SQL AST 校验只认可授权表。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_two_table_join_full_chain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_chain(
            monkeypatch, "hybrid_rrf_graph", self._snapshot(), _AcceptanceVectorStore()
        )
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_context(monkeypatch)
        state = _base_state("统计每个客户的订单总额")

        # Act：retrieve_schema_node（真实混合筛选 + JOIN 路径写回）
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：两表进入 relevant_tables，无关表被筛掉
        table_names = {table["name"] for table in result["relevant_tables"]}
        assert {"customers", "orders"} <= table_names
        assert len(result["relevant_tables"]) < 39
        # Assert 2：JOIN 路径写回且覆盖两表两端字段
        join_paths = result["schema_join_paths"]
        assert join_paths, "两表直连路径必须写回 state"
        path_tables = {name.lower() for path in join_paths for name in path["tables"]}
        assert {"customers", "orders"} <= path_tables
        edge_pairs = {
            (edge["from_table"].lower(), edge["from_column"].lower(), edge["to_table"].lower(), edge["to_column"].lower())
            for path in join_paths
            for edge in path["edges"]
        }
        assert any(
            {"customers", "orders"} == {pair[0], pair[2]}
            and {"customer_id", "id"} == {pair[1], pair[3]}
            for pair in edge_pairs
        ), f"JOIN 路径必须携带两端字段，实际: {edge_pairs}"

        # Act：SQL AST 校验——两表 JOIN SQL 通过幻觉校验，且 AST 提取的表与授权表一致
        from src.graph.nodes.generate_sql import _check_table_hallucination

        sql = (
            "SELECT c.customer_name, SUM(o.amount) AS total_amount "
            "FROM customers AS c JOIN orders AS o ON o.customer_id = c.id "
            "GROUP BY c.customer_name"
        )
        hallucination = _check_table_hallucination(sql, result["relevant_tables"], "mysql")
        assert hallucination == []
        import sqlglot
        from sqlglot import exp

        parsed_tables = {
            str(table.name).lower()
            for statement in sqlglot.parse(sql, read="mysql")
            for table in statement.find_all(exp.Table)
        }
        # Assert：AST 提取的物理表恰好是两表（无别名误判、无编造表）
        assert parsed_tables == {"customers", "orders"}

        # Act：越权表在两表场景同样被拦截
        assert _check_table_hallucination(
            "SELECT * FROM secret_ledger", result["relevant_tables"], "mysql"
        ) == ["secret_ledger"]


class TestThreeHopBridgeAcceptance:
    """补缺验收：三跳桥接表 A→B→C→D 链，召回 A/D 后图补全 B/C。"""

    # 方法作用：构造 sales_orders→hop_first→hop_second→region_dim 三跳链快照。
    # Args: 无。
    # Returns: SchemaSnapshot。
    @staticmethod
    def _snapshot() -> SchemaSnapshot:
        tables = _misc_tables()
        tables.append(
            TableSchema(
                "sales_orders",
                description="订单事实表",
                columns=[ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("hop_path_id", "INT")],
                relations=[TableRelation(target_table="hop_first", join_key="hop_path_id", relation_type="many_to_one", target_column="id")],
            )
        )
        tables.append(
            TableSchema(
                "hop_first",
                description="流转中转层一",
                columns=[ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("next_hop_id", "INT")],
                relations=[TableRelation(target_table="hop_second", join_key="next_hop_id", relation_type="many_to_one", target_column="id")],
            )
        )
        tables.append(
            TableSchema(
                "hop_second",
                description="流转中转层二",
                columns=[ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("region_ref_id", "INT")],
                relations=[TableRelation(target_table="region_dim", join_key="region_ref_id", relation_type="many_to_one", target_column="id")],
            )
        )
        tables.append(
            TableSchema(
                "region_dim",
                description="区域维表",
                columns=[ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("region_name", "VARCHAR", comment="区域名称")],
            )
        )
        return SchemaSnapshot(tables)

    # 验证三跳链路：BM25 只召回两端（A/D），Schema Graph 三跳补全中转表（B/C）。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_three_hop_chain_completes_middle_tables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange：先固化「词面/内容只命中两端」的前提——直接用 BM25 索引验证中转表不可达。
        from src.knowledge.bm25_retriever import Bm25Config, Bm25Index
        from src.knowledge.schema_manager import SchemaManager

        snapshot = self._snapshot()
        docs = SchemaManager._schema_corpus_docs(snapshot.tables, "ecommerce", 1)
        index = Bm25Index(Bm25Config())
        index.rebuild(docs)
        bm25_only_hits = {item.title for item in index.search("统计每个订单的区域分布", filters=None, top_k=10)}

        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_chain(
            monkeypatch, "hybrid_rrf_graph", snapshot, _AcceptanceVectorStore()
        )
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_context(monkeypatch)
        state = _base_state("统计每个订单的区域分布")

        # Act：retrieve_schema_node 全链路
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：BM25 词面只命中两端事实/维表，中转表不进词面召回（图补全是唯一来源）
        assert bm25_only_hits == {"sales_orders", "region_dim"}
        # Assert 2：两端 + 两张中转表全部进入 relevant_tables
        table_names = {table["name"] for table in result["relevant_tables"]}
        assert {"sales_orders", "hop_first", "hop_second", "region_dim"} <= table_names
        # Assert 3：存在一条覆盖四表三边的完整 JOIN 路径
        join_paths = result["schema_join_paths"]
        full_paths = [
            path for path in join_paths
            if {name.lower() for name in path["tables"]} == {"sales_orders", "hop_first", "hop_second", "region_dim"}
        ]
        assert full_paths, "必须补全出 A→B→C→D 三跳完整路径"
        path = full_paths[0]
        assert len(path["edges"]) == 3
        assert all(
            str(edge["to_column"] or "").strip() for edge in path["edges"]
        ), "三跳路径每条边都必须携带目标列，不得输出残缺 JOIN"

        # Act：四表 JOIN SQL 通过幻觉校验
        from src.graph.nodes.generate_sql import _check_table_hallucination

        sql = (
            "SELECT r.region_name, COUNT(*) AS order_count "
            "FROM region_dim r "
            "JOIN hop_second h2 ON h2.region_ref_id = r.id "
            "JOIN hop_first h1 ON h1.next_hop_id = h2.id "
            "JOIN sales_orders s ON s.hop_path_id = h1.id "
            "GROUP BY r.region_name"
        )
        # Assert 4：桥接补全的中转表不再被视为幻觉
        assert _check_table_hallucination(sql, result["relevant_tables"], "mysql") == []


class TestChineseLexicalSeedAcceptance:
    """补缺验收：中文业务术语——词面种子通道参与图补全。"""

    # 方法作用：构造 department_dim/employee_fact 快照（employee_fact 无查询词面）。
    # Args: 无。
    # Returns: SchemaSnapshot。
    @staticmethod
    def _snapshot() -> SchemaSnapshot:
        tables = _misc_tables()
        tables.append(
            TableSchema(
                "department_dim",
                description="部门维表",
                columns=[ColumnInfo("id", "INT", is_primary_key=True), ColumnInfo("unit_name", "VARCHAR")],
                relations=[TableRelation(target_table="employee_fact", join_key="id", relation_type="one_to_many", target_column="department_id")],
            )
        )
        tables.append(
            TableSchema(
                "employee_fact",
                description="人员花名册记录",
                columns=[
                    ColumnInfo("id", "INT", is_primary_key=True),
                    ColumnInfo("department_id", "INT"),
                    ColumnInfo("staff_no", "VARCHAR"),
                ],
                relations=[TableRelation(target_table="department_dim", join_key="department_id", relation_type="many_to_one", target_column="id")],
            )
        )
        return SchemaSnapshot(tables)

    # 验证词面种子通道：BM25/Exact/Dense 均看不到 employee_fact，仅靠中文词面
    # 「员工 → employee」种子进图后经桥接补全召回。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_lexical_seed_bridges_chinese_term_to_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        from src.knowledge.bm25_retriever import Bm25Config, Bm25Index
        from src.knowledge.schema_manager import SchemaManager

        query = "统计每个部门的员工数量"
        snapshot = self._snapshot()
        # 前提 1：词面种子通道命中两张表（中文业务词 → 表名片段）
        lexical_tables = SchemaManager._lexical_hit_tables(query, snapshot.tables)
        assert {"department_dim", "employee_fact"} <= lexical_tables
        # 前提 2：BM25 词面只命中 department_dim（employee_fact 的表名/描述/列名均无查询词面）
        docs = SchemaManager._schema_corpus_docs(snapshot.tables, "org", 1)
        index = Bm25Index(Bm25Config())
        index.rebuild(docs)
        bm25_hits = {item.title for item in index.search(query, filters=None, top_k=10)}
        assert "department_dim" in bm25_hits
        assert "employee_fact" not in bm25_hits

        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_chain(
            monkeypatch, "hybrid_rrf_graph", snapshot, _AcceptanceVectorStore()
        )
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_context(monkeypatch)
        state = _base_state(query)

        # Act
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：employee_fact 被补全进 relevant_tables（唯一来源 = 词面种子 + 图补全）
        table_names = {table["name"] for table in result["relevant_tables"]}
        assert {"department_dim", "employee_fact"} <= table_names
        # Assert 2：JOIN 路径连接两表并携带两端字段
        join_paths = result["schema_join_paths"]
        assert join_paths
        edge_pairs = {
            (edge["from_table"].lower(), edge["from_column"].lower(), edge["to_column"].lower())
            for path in join_paths
            for edge in path["edges"]
        }
        assert any(
            pair[0] == "employee_fact" and pair[1] == "department_id" and pair[2] == "id"
            for pair in edge_pairs
        ), f"路径必须携带 employee_fact.department_id → department_dim.id，实际: {edge_pairs}"


class TestEnumGroundingAcceptance:
    """补缺验收：枚举值匹配——知识库枚举字典加载、过滤后进 Prompt。"""

    # 方法作用：构造三枚枚举知识条目（两枚属于 orders，一枚属于不在快照的 devices）。
    # Args: 无。
    # Returns: 条目字典列表。
    @staticmethod
    def _enum_entries() -> list[dict[str, Any]]:
        def entry(entry_id: str, table: str, column: str, values: str) -> dict[str, Any]:
            return {
                "id": entry_id,
                "content": f"{column} 取值说明",
                "metadata": {
                    "category": "enum_value",
                    "datasource": "ecommerce",
                    "table_name": table,
                    "column_name": column,
                    "enum_values": values,
                    "visibility": "tenant",
                    "tenant_id": 7,
                },
            }

        return [
            entry("enum-pay", "orders", "pay_status", "已支付|未支付"),
            entry("enum-channel", "orders", "channel_code", "直营|分销"),
            entry("enum-devices", "devices", "device_status", "在线|离线"),
        ]

    # 验证枚举链路：知识库枚举加载进 state → 相关表列内联渲染 → 无关表枚举被过滤 →
    # 快照缺失列的枚举进入 grounding 枚举段。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_enum_dictionary_filtered_into_prompt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        import src.config as config_module
        import src.graph.nodes.retrieve_schema as retrieve_module
        from src.graph.nodes.generate_sql import build_sql_grounding_context, format_schema_for_prompt

        _patch_schema_chain(
            monkeypatch,
            "hybrid_rrf_graph",
            _big_snapshot(),
            _AcceptanceVectorStore(enum_entries=self._enum_entries()),
        )
        # 知识上下文走真实加载（空命中不报错），枚举加载走真实 _load_enum_dictionary。
        _patch_knowledge_context(monkeypatch)
        _patch_knowledge_acl(monkeypatch)
        # grounding 的枚举过滤按配置模式生效（与检索模式的模块级打桩互不影响）。
        monkeypatch.setattr(
            config_module, "get_settings", lambda: SimpleNamespace(retrieval_mode="hybrid_rrf_graph")
        )
        state = _base_state("统计每个部门的销售总额")

        # Act
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：三枚枚举全部进入 state.enum_dictionary
        enum_dictionary = result["enum_dictionary"]
        assert set(enum_dictionary) == {"orders.pay_status", "orders.channel_code", "devices.device_status"}
        assert enum_dictionary["orders.pay_status"] == ["已支付", "未支付"]
        # Assert 2：快照存在的列内联携带枚举值
        orders = next(table for table in result["relevant_tables"] if table["name"] == "orders")
        pay_status = next(column for column in orders["columns"] if column["name"] == "pay_status")
        assert pay_status["enum_values"] == ["已支付", "未支付"]

        # Act：grounding 组装（真实 _filter_grounding_enums 过滤路径）
        grounding = build_sql_grounding_context({**state, **result}, prompt_tables=result["relevant_tables"])
        schema_text = format_schema_for_prompt(result["relevant_tables"], "mysql")

        # Assert 3：无关表（devices）枚举被整条过滤，不得进 Prompt
        assert "devices.device_status" not in grounding
        assert "在线" not in grounding
        # Assert 4：Prompt 表相关、Schema 行内未渲染的枚举进入「字段合法枚举」段
        assert "### 字段合法枚举" in grounding
        assert "orders.channel_code" in grounding
        assert "直营" in grounding
        # Assert 5：快照列的枚举通过 Schema 行内渲染进入 Prompt（另一条注入面）
        assert "已支付" in schema_text
        # Assert 6：行内已渲染的枚举不再重复进枚举段（去重）
        assert "orders.pay_status" not in grounding


class TestEmptyKnowledgeAcceptance:
    """补缺验收：知识库无结果——空语料与无命中都不报错，grounding 有占位文案。"""

    # 验证知识库为空（count=0）与有语料但无命中两种形态都安全降级。
    # Args: monkeypatch - 依赖替换工具；total - 替身返回的知识总数。
    # Returns: 无。
    @pytest.mark.parametrize("total", [0, 3], ids=["empty_corpus", "no_match"])
    async def test_empty_knowledge_degrades_without_error(self, monkeypatch: pytest.MonkeyPatch, total: int) -> None:
        # Arrange：真实 _load_knowledge_context（不 Mock），store 无任何命中。
        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_chain(
            monkeypatch, "hybrid_rrf_graph", _big_snapshot(), _AcceptanceVectorStore(total=total)
        )
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_acl(monkeypatch)
        state = _base_state("统计每个部门的销售总额")

        # Act
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert：无异常、知识段为空、来源摘要为空
        assert result["long_term_memories_text"] == ""
        assert result["activated_knowledge"] == []
        # 核心表检索不受知识库空转影响
        table_names = {table["name"] for table in result["relevant_tables"]}
        assert {"departments", "orders"} <= table_names

    # 验证无任何业务证据时 grounding 输出明确占位文案（而非空串）。
    # Args: 无。
    # Returns: 无。
    async def test_grounding_placeholder_when_no_evidence(self) -> None:
        # Arrange：无意图、无规则、无枚举、无示例、无 JOIN 缺口的极小状态。
        from src.graph.nodes.generate_sql import build_sql_grounding_context

        state: dict[str, Any] = {
            "user_query": "统计每个部门的销售总额",
            "datasource": "ecommerce",
            "tenant_id": 1,
            "user_id": 1,
            "session_id": "acceptance-empty",
            "retry_count": 0,
        }

        # Act
        grounding = build_sql_grounding_context(state, prompt_tables=[])

        # Assert：占位文案明确而非空串
        assert grounding == "(无额外业务证据，以 Schema 为准)"


class TestVectorBackendFailureAcceptance:
    """补缺验收：向量后端不可用——Dense 通道故障，BM25/Exact/图补全仍工作。"""

    # 验证 store.search 抛错时混合筛选明确降级：Dense 失败、词面通道与图补全不受影响。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_dense_failure_degrades_to_lexical_channels(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        import src.graph.nodes.retrieve_schema as retrieve_module

        store = _AcceptanceVectorStore(search_error=True)
        _patch_schema_chain(monkeypatch, "hybrid_rrf_graph", _big_snapshot(), store)
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_context(monkeypatch)
        state = _base_state("统计每个部门的销售总额")

        # Act
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：Dense 通道确实发起过调用并失败（非被静默跳过）
        assert store.search_calls >= 1
        # Assert 2：BM25/词面 + 图补全照常选出核心链，未回退全量 40 表
        table_names = {table["name"] for table in result["relevant_tables"]}
        assert {"departments", "orders"} <= table_names
        assert "employees" in table_names
        assert len(result["relevant_tables"]) < 40
        # Assert 3：JOIN 路径仍然写回
        assert result["schema_join_paths"]

    # 验证向量后端故障在知识检索侧同样不阻塞节点：异常被吸收为空知识段。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_knowledge_search_backend_failure_absorbed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange：不 Mock _load_knowledge_context，让真实链路踩到 search 故障。
        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_chain(
            monkeypatch, "hybrid_rrf_graph", _big_snapshot(), _AcceptanceVectorStore(search_error=True)
        )
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_acl(monkeypatch)
        state = _base_state("统计每个部门的销售总额")

        # Act
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert：后端故障降级为空知识段，节点正常产出
        assert result["long_term_memories_text"] == ""
        assert result["activated_knowledge"] == []


class TestUnauthorizedTableAcceptance:
    """补缺验收：越权表防护——不在授权语料 → 图补全不可达 → SQL 幻觉拦截。"""

    # 验证未授权表在检索与生成两层的完整拦截链。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_unauthorized_table_unreachable_and_blocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange：授权快照（_big_snapshot）不含 secret_payroll；查询提及薪资话题。
        import src.graph.nodes.generate_sql as generate_module
        import src.graph.nodes.retrieve_schema as retrieve_module

        _patch_schema_fetch(monkeypatch, "hybrid_rrf_graph")
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_context(monkeypatch)
        state = _base_state("统计每个部门的员工工资总额")

        # Act：检索层
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：越权表不在语料（不进 relevant_tables）
        table_names = {table["name"] for table in result["relevant_tables"]}
        assert "secret_payroll" not in table_names
        # Assert 2：图补全也不可达（JOIN 路径全部落在授权表内）
        path_tables = {
            name.lower()
            for path in result["schema_join_paths"]
            for name in path["tables"]
        }
        assert path_tables and "secret_payroll" not in path_tables
        # Assert 3：授权核心链照常召回（查询命中 departments/employees，图连接两表；
        # orders 与两个种子无路径关联，按设计不进本查询语料）
        assert {"departments", "employees"} <= table_names

        # Act：生成层——Fake LLM 输出引用越权表的 SQL
        sql = (
            "SELECT e.emp_name, s.base_salary FROM employees e "
            "JOIN secret_payroll s ON s.employee_id = e.id"
        )
        monkeypatch.setattr(generate_module, "is_llm_available", lambda: True)
        monkeypatch.setattr(generate_module, "_llm_generate", AsyncMock(return_value=(sql, "", "")))
        generated = await generate_module.generate_sql_node({**state, **result}, {})

        # Assert 4：越权表被幻觉校验拦截并触发重试
        assert generated["validation_errors"], "越权表引用必须被拦截"
        assert generated["validation_errors"][0]["type"] == "hallucination"
        assert generated["validation_errors"][0]["unknown_tables"] == ["secret_payroll"]
        assert generated["retry_count"] == 1


class TestFiveRetrievalModes:
    """补缺验收：五种模式从配置到节点生效的差异验证（spec/62 模式矩阵）。"""

    # 方法作用：只打桩数据源与向量库；检索模式由被替换的 get_settings 驱动真实解析路径。
    # Args: monkeypatch - pytest 补丁工具；snapshot - 授权快照；store - 向量库替身。
    # Returns: 无。
    @staticmethod
    def _patch_settings_driven_chain(
        monkeypatch: pytest.MonkeyPatch,
        snapshot: SchemaSnapshot,
        store: _AcceptanceVectorStore,
    ) -> None:
        import src.knowledge.schema_manager as schema_manager_module

        manager = schema_manager_module.SchemaManager(datasource_cache=SimpleNamespace())

        async def fake_fetch(datasource_name: str, user_query: str = "", *, tenant_id: int | None = None):
            return await manager._filter_relevant_tables(
                snapshot, user_query, datasource_name, tenant_id=tenant_id
            )

        monkeypatch.setattr(
            schema_manager_module, "get_schema_manager", lambda: SimpleNamespace(get_or_fetch_schema=fake_fetch)
        )
        # 检索模式不在此打桩：由测试用例替换 get_settings 走真实解析路径。
        import src.memory.vector_store as vector_store_module

        async def _fake_get_store() -> _AcceptanceVectorStore:
            return store

        monkeypatch.setattr(vector_store_module, "get_vector_store", _fake_get_store)

    # 方法作用：打桩动态 Few-shot 的长期记忆来源。
    # Args: monkeypatch - pytest 补丁工具。
    # Returns: 无。
    @staticmethod
    def _patch_few_shot_memory(monkeypatch: pytest.MonkeyPatch) -> None:
        import src.memory.long_term_store as memory_module

        class _FakeMemoryStore:
            async def search(self, query, memory_type=None, top_k=5, *, identity=None):
                return [
                    SimpleNamespace(
                        id="tpl-mode-full",
                        payload={
                            "question": "统计各部门销售",
                            "sql": (
                                "SELECT d.dept_name, SUM(o.amount) AS total "
                                "FROM departments d JOIN orders o ON o.dept_id = d.id "
                                "GROUP BY d.dept_name"
                            ),
                            "dialect": "clickhouse",
                        },
                        confidence=0.9,
                        content="",
                    )
                ]

        async def _fake_memory_store() -> _FakeMemoryStore:
            return _FakeMemoryStore()

        monkeypatch.setattr(memory_module, "get_long_term_memory_store", _fake_memory_store)

    # 验证五种模式的节点行为差异：baseline 全量回退无路径；hybrid_rrf 词面召回无图；
    # graph 系写回 JOIN 路径；full 额外产出动态 Few-shot。
    # Args: monkeypatch - 依赖替换工具；mode - 检索模式。
    # Returns: 无。
    @pytest.mark.parametrize(
        "mode",
        ["baseline", "hybrid_rrf", "hybrid_rrf_graph", "hybrid_rrf_graph_rerank", "full"],
    )
    async def test_mode_drives_node_behavior(self, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
        # Arrange：get_settings 返回带 retrieval_mode 的替身 settings（SimpleNamespace）。
        import src.config as config_module
        import src.graph.nodes.retrieve_schema as retrieve_module

        self._patch_settings_driven_chain(monkeypatch, _big_snapshot(), _AcceptanceVectorStore())
        monkeypatch.setattr(
            config_module, "get_settings", lambda: SimpleNamespace(retrieval_mode=mode)
        )
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_context(monkeypatch)
        if mode == "full":
            self._patch_few_shot_memory(monkeypatch)
        state = _base_state("统计每个部门的销售总额")

        # Act
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert：按模式断言差异
        table_names = {table["name"] for table in result["relevant_tables"]}
        if mode == "baseline":
            # 全量回退（语义搜索无结果兜底）、无 JOIN 路径、无动态 Few-shot
            assert len(result["relevant_tables"]) == 40
            assert result["schema_join_paths"] == []
            assert result["few_shot_examples"] == []
            assert {"departments", "employees", "orders"} <= table_names
            return
        # 非 baseline：混合筛选生效，无关表被筛掉
        assert len(result["relevant_tables"]) < 40
        assert "departments" in table_names
        if mode == "hybrid_rrf":
            # 无图模式：词面只命中 departments（订单词未出现），无 JOIN 路径
            assert result["schema_join_paths"] == []
            assert "employees" not in table_names
        else:
            # graph 系模式：JOIN 路径写回、桥接表补全
            assert result["schema_join_paths"], f"{mode} 必须写回 JOIN 路径"
            assert "employees" in table_names
        if mode == "full":
            # full 模式：动态 Few-shot 从长期记忆进入 state
            few_shot = result["few_shot_examples"]
            assert few_shot and few_shot[0]["template_id"] == "tpl-mode-full"
        else:
            assert result["few_shot_examples"] == []

    # 验证 grounding 枚举过滤按模式生效：baseline 原样注入，hybrid 系只保留 Prompt 表相关枚举。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    @pytest.mark.parametrize(
        ("mode", "expect_unfiltered"),
        [
            ("baseline", True),
            ("hybrid_rrf", False),
            ("hybrid_rrf_graph", False),
            ("hybrid_rrf_graph_rerank", False),
            ("full", False),
        ],
    )
    async def test_grounding_enum_filtering_differs_by_mode(
        self, monkeypatch: pytest.MonkeyPatch, mode: str, expect_unfiltered: bool
    ) -> None:
        # Arrange
        import src.config as config_module
        from src.graph.nodes.generate_sql import build_sql_grounding_context
        from src.graph.context import build_request_context, build_routing_context

        monkeypatch.setattr(
            config_module, "get_settings", lambda m=mode: SimpleNamespace(retrieval_mode=m)
        )
        state: dict[str, Any] = {
            "user_query": "统计每个部门的销售总额",
            "datasource": "ecommerce",
            "tenant_id": 1,
            "user_id": 1,
            "intent": "aggregation",
            "session_id": "acceptance-mode",
            "retry_count": 0,
            "enum_dictionary": {
                "orders.pay_status": ["已支付", "未支付"],
                "devices.device_status": ["在线", "离线"],
            },
        }
        state["routing_context"] = build_routing_context(state).model_dump()
        state["request_context"] = build_request_context(state).model_dump()
        # Prompt 只含 orders（无行内枚举渲染），devices 不在 Prompt 表集合。
        prompt_tables = [
            {"name": "orders", "columns": [{"name": "id", "type": "INT"}], "relations": []}
        ]

        # Act
        grounding = build_sql_grounding_context(state, prompt_tables=prompt_tables)

        # Assert：Prompt 表相关枚举全模式保留；无关表枚举仅 baseline 保留
        assert "orders.pay_status" in grounding
        assert ("devices.device_status" in grounding) is expect_unfiltered

    # 验证 Few-shot 注入上限读配置：截断、清零与超上限夹取。
    # Args: monkeypatch - 依赖替换工具。
    # Returns: 无。
    async def test_few_shot_limit_reads_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        import src.config as config_module
        from src.graph.context import build_request_context, build_routing_context
        from src.graph.nodes.generate_sql import build_sql_grounding_context

        state: dict[str, Any] = {
            "user_query": "统计每个部门的销售总额",
            "datasource": "ecommerce",
            "tenant_id": 1,
            "user_id": 1,
            "intent": "aggregation",
            "session_id": "acceptance-limit",
            "retry_count": 0,
            "few_shot_examples": [
                {"question": f"示例问题 {index}", "sql": f"SELECT {index} FROM orders"}
                for index in range(1, 6)
            ],
        }
        state["routing_context"] = build_routing_context(state).model_dump()
        state["request_context"] = build_request_context(state).model_dump()

        # Act / Assert 1：上限 2 → 只渲染前两条
        monkeypatch.setattr(
            config_module,
            "get_settings",
            lambda: SimpleNamespace(retrieval_mode="full", retrieval_few_shot_max=2),
        )
        grounding = build_sql_grounding_context(state, prompt_tables=None)
        assert "示例问题 1" in grounding
        assert "示例问题 3" not in grounding

        # Act / Assert 2：上限 0 → 示例段整体不出现
        monkeypatch.setattr(
            config_module,
            "get_settings",
            lambda: SimpleNamespace(retrieval_mode="full", retrieval_few_shot_max=0),
        )
        grounding = build_sql_grounding_context(state, prompt_tables=None)
        assert "### 已验证 SQL 示例" not in grounding

        # Act / Assert 3：超上限夹取到 5 → 五条全部渲染
        monkeypatch.setattr(
            config_module,
            "get_settings",
            lambda: SimpleNamespace(retrieval_mode="full", retrieval_few_shot_max=99),
        )
        grounding = build_sql_grounding_context(state, prompt_tables=None)
        assert "示例问题 5" in grounding


class TestDialectBridgeChainAcceptance:
    """补缺验收：ClickHouse/MySQL/PostgreSQL 三方言桥接表全链路。"""

    # 验证三方言：retrieve_schema 方言写回正确、方言原生引用（含引号）的桥接 SQL
    # 通过幻觉校验、generate_sql_node 把真实方言传给 LLM 与校验层。
    # Args: monkeypatch - 依赖替换工具；dialect - 数据源方言；quote - 方言标识符引号。
    # Returns: 无。
    @pytest.mark.parametrize(
        ("dialect", "quote"),
        [("clickhouse", "`"), ("mysql", "`"), ("postgres", '"')],
    )
    async def test_bridge_chain_survives_per_dialect(
        self, monkeypatch: pytest.MonkeyPatch, dialect: str, quote: str
    ) -> None:
        # Arrange
        import src.graph.nodes.generate_sql as generate_module
        import src.graph.nodes.retrieve_schema as retrieve_module
        from src.graph.nodes.generate_sql import _check_table_hallucination

        _patch_schema_fetch(monkeypatch, "hybrid_rrf_graph")
        monkeypatch.setattr(retrieve_module, "_load_enum_dictionary", AsyncMock(return_value={}))
        _patch_knowledge_context(monkeypatch)
        state = _base_state("统计每个部门的销售总额", dialect=dialect)

        # Act：检索层
        result = await retrieve_module.retrieve_schema_node(state)

        # Assert 1：方言写回 state（Registry 未命中时回退请求方言，不再硬编码 clickhouse）
        assert result["dialect"] == dialect
        assert {"departments", "employees", "orders"} <= {
            table["name"] for table in result["relevant_tables"]
        }

        # Act：方言原生引用（含标识符引号）的桥接 SQL 校验
        q = quote
        sql = (
            f"SELECT d.{q}dept_name{q}, SUM(o.{q}amount{q}) AS total_amount "
            f"FROM {q}departments{q} AS d "
            f"JOIN {q}employees{q} AS e ON e.{q}department_id{q} = d.{q}id{q} "
            f"JOIN {q}orders{q} AS o ON o.{q}employee_id{q} = e.{q}id{q} "
            f"GROUP BY d.{q}dept_name{q}"
        )
        # Assert 2：三方言的桥接 SQL 都通过幻觉校验（方言解析正确）
        assert _check_table_hallucination(sql, result["relevant_tables"], dialect) == []
        # Assert 3：越权表在三方言下都被拦截
        assert _check_table_hallucination(
            f"SELECT * FROM {quote}secret_payroll{quote}", result["relevant_tables"], dialect
        ) == ["secret_payroll"]

        # Act：生成层——Fake LLM 输出方言 SQL，节点把真实方言传给校验层
        monkeypatch.setattr(generate_module, "is_llm_available", lambda: True)
        llm_generate = AsyncMock(return_value=(sql, "", ""))
        monkeypatch.setattr(generate_module, "_llm_generate", llm_generate)
        generated = await generate_module.generate_sql_node({**state, **result}, {})

        # Assert 4：合法方言 SQL 通过节点校验，方言传参正确
        assert generated["validation_errors"] == []
        assert generated["generated_sql"] == sql
        assert llm_generate.await_args.kwargs["dialect"] == dialect
