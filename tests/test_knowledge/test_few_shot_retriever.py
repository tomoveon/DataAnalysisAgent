"""动态 Few-shot 历史示例检索的单元测试（spec/62 §7）。"""

from __future__ import annotations

from typing import Any

import pytest

from src.knowledge.few_shot_retriever import (
    FewShotExample,
    FewShotRetriever,
    extract_table_refs,
    examples_to_state,
    mask_sql_literals,
    sql_structure_signature,
)
from src.knowledge.retrieval_contracts import FewShotConfig, RetrievalCandidate


class TestSqlMasking:
    """覆盖历史 SQL 脱敏参数化：字符串字面量、长数字与注释清理。"""

    # 验证字符串字面量被替换为占位符。
    # Args: 无。
    # Returns: 无。
    def test_mask_sql_literals_masks_string_literals(self) -> None:
        # Arrange
        sql = "SELECT * FROM orders WHERE tenant_code = 'ACME-001'"
        # Act
        masked = mask_sql_literals(sql)
        # Assert：字面量被参数化，结构保留
        assert "'?'" in masked
        assert "ACME-001" not in masked
        assert "FROM orders" in masked

    # 验证长数字（疑似业务单号/ID）被参数化。
    # Args: 无。
    # Returns: 无。
    def test_mask_sql_literals_masks_long_numbers(self) -> None:
        # Arrange
        sql = "SELECT * FROM payments WHERE trace_no = 20241231000123 AND amount > 100"
        # Act
        masked = mask_sql_literals(sql)
        # Assert
        assert "20241231000123" not in masked
        assert "100" in masked

    # 验证 SQL 注释被清理，防止注释内敏感信息泄漏。
    # Args: 无。
    # Returns: 无。
    def test_mask_sql_literals_strips_comments(self) -> None:
        # Arrange
        sql = "SELECT 1 -- 租户 42 的私有口径\n/* 内部备注 */"
        # Act
        masked = mask_sql_literals(sql)
        # Assert
        assert "租户" not in masked
        assert "内部备注" not in masked

    # 验证空输入安全。
    # Args: 无。
    # Returns: 无。
    def test_mask_sql_literals_empty_input(self) -> None:
        assert mask_sql_literals("") == ""
        assert mask_sql_literals("   ") == ""


class TestTableRefsAndSignature:
    """覆盖表名提取与 AST 结构签名。"""

    # 验证 sqlglot 解析提取表名（含 JOIN）。
    # Args: 无。
    # Returns: 无。
    def test_extract_table_refs_standard_sql(self) -> None:
        # Arrange
        sql = "SELECT u.name, count(*) FROM orders o JOIN users u ON o.user_id = u.id GROUP BY u.name"
        # Act
        refs = extract_table_refs(sql, "clickhouse")
        # Assert
        assert "orders" in refs
        assert "users" in refs

    # 验证解析失败时回退词面正则提取。
    # Args: 无。
    # Returns: 无。
    def test_extract_table_refs_fallback_on_bad_sql(self) -> None:
        # Arrange
        sql = "FROM orders JOIN users ON 1=1 (((broken"
        # Act
        refs = extract_table_refs(sql, "")
        # Assert
        assert "orders" in refs
        assert "users" in refs

    # 验证结构签名对同构 SQL 生成一致文本。
    # Args: 无。
    # Returns: 无。
    def test_sql_structure_signature_is_stable(self) -> None:
        # Arrange
        sql_a = "SELECT sum(amount) FROM orders WHERE status = 1"
        sql_b = "select SUM(amount) from ORDERS where STATUS = 1"
        # Act
        sig_a = sql_structure_signature(sql_a, "clickhouse")
        sig_b = sql_structure_signature(sql_b, "clickhouse")
        # Assert
        assert sig_a == sig_b


class TestFewShotRetriever:
    """覆盖 Few-shot 检索器的过滤、排序、去重与 ACL 边界。"""

    # 构造带记录功能的假记忆存储。
    # Args: memories - 返回的记忆列表。
    # Returns: 假存储对象。
    @staticmethod
    def _fake_memory_store(memories: list[Any]) -> Any:
        class _FakeStore:
            search_calls: list[dict[str, Any]] = []

            async def search(self, query: str, memory_type=None, top_k: int = 5, *, identity=None):
                self.search_calls.append({"query_len": len(query), "top_k": top_k})
                return memories

        return _FakeStore()

    # 验证方言不匹配的模板被过滤。
    # Args: 无。
    # Returns: 无。
    async def test_dialect_mismatch_filtered(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        memory = type(
            "M",
            (),
            {
                "id": "tpl-1",
                "payload": {"question": "查订单", "sql": "SELECT 1 FROM orders", "dialect": "mysql"},
                "confidence": 0.9,
                "content": "问题: 查订单",
            },
        )()
        retriever = FewShotRetriever(FewShotConfig(max_examples=3), self._fake_memory_store([memory]))
        # Act
        examples = await retriever.retrieve("查订单", dialect="clickhouse")
        # Assert：mysql 模板不进 clickhouse 场景
        assert examples == []

    # 验证低置信度模板被过滤。
    # Args: 无。
    # Returns: 无。
    async def test_low_confidence_filtered(self) -> None:
        # Arrange
        memory = type(
            "M",
            (),
            {
                "id": "tpl-2",
                "payload": {"question": "查订单", "sql": "SELECT 1 FROM orders", "dialect": "clickhouse"},
                "confidence": 0.3,
                "content": "",
            },
        )()
        retriever = FewShotRetriever(
            FewShotConfig(max_examples=3, min_confidence=0.6), self._fake_memory_store([memory])
        )
        # Act
        examples = await retriever.retrieve("查订单", dialect="clickhouse")
        # Assert
        assert examples == []

    # 验证 Schema 中不存在的表被剔除。
    # Args: 无。
    # Returns: 无。
    async def test_unknown_table_filtered_by_schema(self) -> None:
        # Arrange
        memory = type(
            "M",
            (),
            {
                "id": "tpl-3",
                "payload": {
                    "question": "查库存",
                    "sql": "SELECT 1 FROM warehouse_stock",
                    "dialect": "clickhouse",
                },
                "confidence": 0.9,
                "content": "",
            },
        )()
        retriever = FewShotRetriever(FewShotConfig(max_examples=3), self._fake_memory_store([memory]))
        # Act
        examples = await retriever.retrieve(
            "查订单", dialect="clickhouse", schema_tables={"orders", "users"}
        )
        # Assert
        assert examples == []

    # 验证示例被脱敏后输出。
    # Args: 无。
    # Returns: 无。
    async def test_output_is_masked(self) -> None:
        # Arrange
        memory = type(
            "M",
            (),
            {
                "id": "tpl-4",
                "payload": {
                    "question": "查大额订单",
                    "sql": "SELECT * FROM orders WHERE code = 'SECRET-999' LIMIT 10",
                    "dialect": "clickhouse",
                },
                "confidence": 0.9,
                "content": "",
            },
        )()
        retriever = FewShotRetriever(FewShotConfig(max_examples=3), self._fake_memory_store([memory]))
        # Act
        examples = await retriever.retrieve("查大额订单", dialect="clickhouse")
        # Assert
        assert len(examples) == 1
        assert "SECRET-999" not in examples[0].sql

    # 验证结构高度重复的示例被去重，只保留高分一条。
    # Args: 无。
    # Returns: 无。
    async def test_structural_duplicates_deduped(self) -> None:
        # Arrange
        memories = [
            type(
                "M",
                (),
                {
                    "id": f"tpl-{index}",
                    "payload": {
                        "question": "查订单金额",
                        "sql": f"SELECT sum(order_amount) FROM orders WHERE status = {index}",
                        "dialect": "clickhouse",
                    },
                    "confidence": 0.9,
                    "content": "",
                },
            )()
            for index in range(1, 4)
        ]
        retriever = FewShotRetriever(
            FewShotConfig(max_examples=3, dedup_structure_threshold=0.85),
            self._fake_memory_store(memories),
        )
        # Act
        examples = await retriever.retrieve("统计订单金额", dialect="clickhouse")
        # Assert：三份同构模板只保留一条
        assert len(examples) == 1

    # 验证不强制填满示例数量：只有 1 条可用时返回 1 条。
    # Args: 无。
    # Returns: 无。
    async def test_does_not_force_fill(self) -> None:
        # Arrange
        memory = type(
            "M",
            (),
            {
                "id": "tpl-9",
                "payload": {"question": "查用户", "sql": "SELECT 1 FROM users", "dialect": "clickhouse"},
                "confidence": 0.9,
                "content": "",
            },
        )()
        retriever = FewShotRetriever(FewShotConfig(max_examples=3), self._fake_memory_store([memory]))
        # Act
        examples = await retriever.retrieve("查用户", dialect="clickhouse")
        # Assert
        assert len(examples) == 1

    # 验证知识库 few_shot 候选与记忆模板合并，且数据源不匹配的知识候选被过滤。
    # Args: 无。
    # Returns: 无。
    async def test_knowledge_candidates_merged_with_datasource_filter(self) -> None:
        # Arrange
        retriever = FewShotRetriever(FewShotConfig(max_examples=3))
        candidates = [
            RetrievalCandidate(
                resource_id="kb-sql-1",
                resource_type="few_shot",
                title="GMV 示例",
                content="```sql\nSELECT sum(order_amount) FROM orders WHERE pay_status = 1\n```",
                metadata={
                    "question": "上个月GMV",
                    "dialect": "clickhouse",
                    "datasource": "ecommerce",
                    "confidence": 0.8,
                },
            ),
            RetrievalCandidate(
                resource_id="kb-sql-2",
                resource_type="few_shot",
                title="其他源示例",
                content="```sql\nSELECT 1 FROM devices\n```",
                metadata={
                    "question": "设备故障",
                    "dialect": "clickhouse",
                    "datasource": "manufacturing",
                    "confidence": 0.8,
                },
            ),
        ]
        # Act
        examples = await retriever.retrieve(
            "统计GMV",
            dialect="clickhouse",
            datasource="ecommerce",
            extra_candidates=candidates,
        )
        # Assert
        assert len(examples) == 1
        assert examples[0].template_id == "kb-sql-1"

    # 验证 examples_to_state 输出 generate_sql grounding 兼容字段。
    # Args: 无。
    # Returns: 无。
    def test_examples_to_state_contract(self) -> None:
        # Arrange
        example = FewShotExample(
            question="查GMV", sql="SELECT 1", dialect="clickhouse", template_id="tpl-1", score=0.9
        )
        # Act
        state = examples_to_state([example])
        # Assert
        assert state[0]["question"] == "查GMV"
        assert state[0]["sql"] == "SELECT 1"
        assert state[0]["template_id"] == "tpl-1"
