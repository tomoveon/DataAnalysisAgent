"""VectorStore 外部查询向量（query_vector）契约与请求级编码复用测试。

覆盖 spec/62 §4.3：三后端的 query_vector 透传与维度回退、embed_query /
embedding_fingerprint 基类契约，以及 LongTermMemoryStore.search 三范围共用一次编码。
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.memory.vector_store import (
    MetadataFilters,
    VectorEntry,
    VectorSearchResult,
    VectorStore,
)
from tests.test_memory.test_vector_store_pg import FakePool

logger = logging.getLogger(__name__)


class _TextOnlyVectorStore(VectorStore):
    """只支持文本编码路径的最小实现，模拟未升级外部向量的后端。"""

    # 方法作用：初始化查询记录容器。
    # Args: self - 当前替身。
    # Returns: 无返回值。
    def __init__(self) -> None:
        self.last_query = ""
        self.last_query_vector: list[float] | None = None

    # 方法作用：按契约忽略 query_vector，走文本编码路径。
    # Args: query - 查询文本；query_vector - 外部查询向量（本实现忽略其值）。
    # Returns: 空结果列表。
    async def search(self, query: str, top_k: int = 5,
                     filters: MetadataFilters | None = None, *,
                     query_vector: list[float] | None = None) -> list[VectorSearchResult]:
        self.last_query = query
        self.last_query_vector = query_vector
        logger.debug("TextOnlyVectorStore search", query_vector_passed=query_vector is not None)
        return []

    # 方法作用：按 ID 精确获取（测试场景恒为空）。
    # Args: entry_id - 文档 ID。
    # Returns: None。
    async def get_by_id(self, entry_id: str) -> VectorEntry | None:
        return None

    # 方法作用：按 metadata 精确过滤（测试场景恒为空）。
    # Args: filters - 过滤条件；limit - 条数上限。
    # Returns: 空列表。
    async def get_by_filter(self, filters: MetadataFilters, limit: int = 100) -> list[VectorEntry]:
        return []

    # 方法作用：批量写入。
    # Args: entries - 待写入条目。
    # Returns: 写入条数。
    async def upsert(self, entries: list[VectorEntry]) -> int:
        return len(entries)

    # 方法作用：按 ID 批量删除。
    # Args: ids - 待删除 ID。
    # Returns: 删除条数。
    async def delete_by_ids(self, ids: list[str]) -> int:
        return len(ids)

    # 方法作用：按 metadata 批量删除。
    # Args: filters - 过滤条件。
    # Returns: 0。
    async def delete_by_filter(self, filters: MetadataFilters) -> int:
        return 0

    # 方法作用：统计条目数。
    # Args: filters - 可选过滤条件。
    # Returns: 0。
    async def count(self, filters: MetadataFilters | None = None) -> int:
        return 0

    # 方法作用：连通性检查。
    # Args: 无。
    # Returns: True。
    async def health_check(self) -> bool:
        return True


class TestVectorStoreQueryVectorContract:
    """覆盖基类外部向量契约：忽略型实现不报错、默认 embed_query 返回 None。"""

    # 方法作用：验证忽略 query_vector 的实现接收该参数不报错。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_ignoring_search_implementation_does_not_raise(self) -> None:
        """不支持外部向量的实现必须忽略 query_vector 并按文本路径返回。"""
        logger.debug("test_ignoring_search_implementation_does_not_raise 入口")
        # Arrange
        store = _TextOnlyVectorStore()

        # Act
        results = await store.search("查询", query_vector=[0.1, 0.2])

        # Assert
        assert results == []
        assert store.last_query == "查询"
        assert store.last_query_vector == [0.1, 0.2]
        logger.info("test_ignoring_search_implementation_does_not_raise 完成")

    # 方法作用：验证未覆写 embed_query 的后端默认返回 None 且不抛异常。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_embed_query_default_returns_none(self) -> None:
        """基类默认无嵌入能力，调用方据此回退文本检索。"""
        logger.debug("test_embed_query_default_returns_none 入口")
        # Arrange
        store = _TextOnlyVectorStore()

        # Act / Assert
        assert await store.embed_query("查询") is None
        logger.info("test_embed_query_default_returns_none 完成")

    # 方法作用：验证基类默认指纹为类名。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_embedding_fingerprint_default_is_class_name(self) -> None:
        """默认指纹只含类名；各后端覆写为模型路径/维度。"""
        logger.debug("test_embedding_fingerprint_default_is_class_name 入口")
        # Act / Assert
        assert _TextOnlyVectorStore().embedding_fingerprint() == "_TextOnlyVectorStore"
        logger.info("test_embedding_fingerprint_default_is_class_name 完成")


class TestPgVectorStoreQueryVector:
    """覆盖 pgvector 的外部查询向量透传、维度回退与 embed_query 契约。"""

    # 方法作用：构造注入 Fake Pool 和 _embed 探针的 Store。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具；connection - Fake 连接。
    # Returns: (PgVectorStore 实例, _embed 探针)。
    def _store(self, monkeypatch: pytest.MonkeyPatch, connection: Any):
        from src.memory.vector_store_pg import PgVectorStore

        store = PgVectorStore("postgresql://test")
        monkeypatch.setattr(store, "_get_pool", AsyncMock(return_value=FakePool(connection)))
        embed = AsyncMock(return_value=[0.5] * 384)
        monkeypatch.setattr(store, "_embed", embed)
        return store, embed

    # 方法作用：验证 384 维外部向量直接透传给 SQL，不再调用文本编码。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_query_vector_skips_text_encoding(self, monkeypatch) -> None:
        """query_vector 路径必须跳过 _embed，并把向量绑定为第一个比较参数。"""
        logger.debug("test_query_vector_skips_text_encoding 入口")
        # Arrange
        connection = AsyncMock()
        connection.fetch.return_value = [{
            "id": "v1", "content": "content",
            "metadata": {"tenant_id": "4"}, "score": 0.9,
        }]
        store, embed = self._store(monkeypatch, connection)
        query_vector = [0.1] * 384

        # Act
        results = await store.search("query", top_k=3, filters={"tenant_id": "4"},
                                     query_vector=query_vector)

        # Assert
        assert results[0].id == "v1"
        embed.assert_not_awaited()
        assert connection.fetch.call_args.args[1] == query_vector
        logger.info("test_query_vector_skips_text_encoding 完成")

    # 方法作用：验证维度不匹配时回退文本编码路径且请求成功。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_dimension_mismatch_falls_back_to_text_encoding(self, monkeypatch) -> None:
        """非 384 维向量不得触达 SQL，必须回退 _embed 并返回结果。"""
        logger.debug("test_dimension_mismatch_falls_back_to_text_encoding 入口")
        # Arrange
        connection = AsyncMock()
        connection.fetch.return_value = [{
            "id": "v1", "content": "content",
            "metadata": {"tenant_id": "4"}, "score": 0.9,
        }]
        store, embed = self._store(monkeypatch, connection)

        # Act
        results = await store.search("query", top_k=3, query_vector=[0.1, 0.2])

        # Assert
        assert results[0].id == "v1"
        embed.assert_awaited_once()
        assert connection.fetch.call_args.args[1] == [0.5] * 384
        logger.info("test_dimension_mismatch_falls_back_to_text_encoding 完成")

    # 方法作用：验证外部向量执行失败时回退文本编码路径且请求成功。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_execution_error_falls_back_to_text_encoding(self, monkeypatch) -> None:
        """服务端维度报错等执行异常必须回退文本路径，不得让请求失败。"""
        logger.debug("test_execution_error_falls_back_to_text_encoding 入口")
        # Arrange
        connection = AsyncMock()
        connection.fetch.side_effect = [
            RuntimeError("expected 384 dimensions"),
            [{"id": "v1", "content": "content", "metadata": {}, "score": 0.9}],
        ]
        store, embed = self._store(monkeypatch, connection)

        # Act
        results = await store.search("query", top_k=3, query_vector=[0.1] * 384)

        # Assert
        assert results[0].id == "v1"
        assert connection.fetch.await_count == 2
        embed.assert_awaited_once()
        logger.info("test_execution_error_falls_back_to_text_encoding 完成")

    # 方法作用：验证 embed_query 正常返回向量、失败时返回 None 不抛异常。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_embed_query_returns_vector_or_none(self, monkeypatch) -> None:
        """embed_query 失败必须返回 None（调用方回退文本检索），不得抛异常。"""
        logger.debug("test_embed_query_returns_vector_or_none 入口")
        # Arrange
        connection = AsyncMock()
        store, embed = self._store(monkeypatch, connection)

        # Act / Assert
        assert await store.embed_query("query") == [0.5] * 384
        embed.side_effect = RuntimeError("model broken")
        assert await store.embed_query("query") is None
        logger.info("test_embed_query_returns_vector_or_none 完成")

    # 方法作用：验证 pgvector 指纹包含后端类型与维度。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_embedding_fingerprint_contains_model_and_dim(self) -> None:
        """指纹必须是 pgvector 前缀且携带 384 维信息。"""
        logger.debug("test_embedding_fingerprint_contains_model_and_dim 入口")
        from src.memory.vector_store_pg import PgVectorStore

        # Act / Assert
        fingerprint = PgVectorStore("postgresql://test").embedding_fingerprint()
        assert fingerprint.startswith("pgvector:")
        assert fingerprint.endswith(":384")
        logger.info("test_embedding_fingerprint_contains_model_and_dim 完成")


class TestChromaVectorStoreQueryVector:
    """覆盖 Chroma 的外部查询向量与文本路径一致性及 embed_query 契约。"""

    # 方法作用：验证注入嵌入函数可编码查询文本。
    # Args: self - pytest 测试类实例；chroma_store - 临时 Chroma VectorStore fixture。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_embed_query_uses_injected_function(self, chroma_store) -> None:
        """embed_query 必须复用 store 生效的嵌入函数。"""
        logger.debug("test_embed_query_uses_injected_function 入口")
        # Act / Assert
        assert await chroma_store.embed_query("任意文本") == [1.0, 0.0, 0.0, 0.0]
        logger.info("test_embed_query_uses_injected_function 完成")

    # 方法作用：验证 query_vector 检索结果与文本路径一致。
    # Args: self - pytest 测试类实例；chroma_store - 临时 Chroma VectorStore fixture。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_search_with_query_vector_matches_text_path(self, chroma_store) -> None:
        """外部向量与文本编码等价时，两条路径必须返回相同候选与分数。"""
        logger.debug("test_search_with_query_vector_matches_text_path 入口")
        # Arrange
        await chroma_store.upsert([VectorEntry(
            id="orders-doc",
            content="订单金额和订单数量",
            metadata={"tenant_id": 4},
            embedding=[1.0, 0.0, 0.0, 0.0],
        )])

        # Act
        by_text = await chroma_store.search("订单", top_k=1)
        by_vector = await chroma_store.search(
            "订单", top_k=1, query_vector=[1.0, 0.0, 0.0, 0.0],
        )

        # Assert
        assert [item.id for item in by_text] == ["orders-doc"]
        assert [item.id for item in by_vector] == ["orders-doc"]
        assert by_vector[0].score == pytest.approx(by_text[0].score)
        logger.info("test_search_with_query_vector_matches_text_path 完成")

    # 方法作用：验证维度不匹配时回退文本编码路径且请求成功。
    # Args: self - pytest 测试类实例；chroma_store - 临时 Chroma VectorStore fixture。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_dimension_mismatch_falls_back_to_text_path(self, chroma_store) -> None:
        """2 维向量查 4 维集合由 Chroma 报错，适配器必须回退文本路径。"""
        logger.debug("test_dimension_mismatch_falls_back_to_text_path 入口")
        # Arrange
        await chroma_store.upsert([VectorEntry(
            id="orders-doc",
            content="订单金额和订单数量",
            metadata={"tenant_id": 4},
            embedding=[1.0, 0.0, 0.0, 0.0],
        )])

        # Act
        results = await chroma_store.search("订单", top_k=1, query_vector=[0.1, 0.2])

        # Assert
        assert [item.id for item in results] == ["orders-doc"]
        logger.info("test_dimension_mismatch_falls_back_to_text_path 完成")

    # 方法作用：验证无嵌入函数时 embed_query 返回 None 且指纹标注 none。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_embed_query_returns_none_without_embedding_function(self) -> None:
        """Collection 未配置嵌入函数且未注入 embedding_fn 时返回 None。"""
        logger.debug("test_embed_query_returns_none_without_embedding_function 入口")
        # Arrange
        from src.memory.vector_store_chroma import ChromaVectorStore

        collection = SimpleNamespace(name="fake-no-embed")
        store = ChromaVectorStore(collection)

        # Act / Assert
        assert await store.embed_query("文本") is None
        assert store.embedding_fingerprint() == "chroma:fake-no-embed:none"
        logger.info("test_embed_query_returns_none_without_embedding_function 完成")

    # 方法作用：验证 Chroma 指纹由集合名与嵌入函数类型组成。
    # Args: self - pytest 测试类实例；chroma_store - 临时 Chroma VectorStore fixture。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_embedding_fingerprint_contains_collection_and_function(self, chroma_store) -> None:
        """指纹必须以 chroma 前缀区分后端，并包含集合名与生效嵌入函数类型。"""
        logger.debug("test_embedding_fingerprint_contains_collection_and_function 入口")
        # Act
        fingerprint = chroma_store.embedding_fingerprint()

        # Assert
        assert fingerprint.startswith("chroma:")
        assert chroma_store._col.name in fingerprint  # noqa: SLF001
        assert "function" in fingerprint
        logger.info("test_embedding_fingerprint_contains_collection_and_function 完成")


class TestMilvusVectorStoreQueryVector:
    """覆盖 Milvus 外部查询向量透传、维度回退与 embed_query 契约。"""

    # 方法作用：构造注入编码探针和假集合的 Store。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具；collection - 假集合；encode - 编码函数替身。
    # Returns: MilvusVectorStore 实例。
    def _store(self, monkeypatch: pytest.MonkeyPatch, collection: Any, encode: Any):
        from src.memory.vector_store_milvus import MilvusVectorStore

        store = MilvusVectorStore()
        monkeypatch.setattr(store, "_get_embed_fn", AsyncMock(return_value=encode))
        monkeypatch.setattr(store, "_get_collection", lambda: collection)
        return store

    # 方法作用：验证外部向量直接透传给 Milvus search，不再调用文本编码。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_query_vector_passes_through_to_milvus(self, monkeypatch) -> None:
        """query_vector 路径必须以 data=[向量] 发起 ANN 检索且不触发编码。"""
        logger.debug("test_query_vector_passes_through_to_milvus 入口")
        # Arrange
        encode = MagicMock(return_value=[[0.1] * 384])
        collection = MagicMock()
        collection.search.return_value = [[]]
        store = self._store(monkeypatch, collection, encode)
        query_vector = [0.5] * 384

        # Act
        result = await store.search("查询", top_k=3, query_vector=query_vector)

        # Assert
        assert result == []
        encode.assert_not_called()
        assert collection.search.call_args.kwargs["data"] == [query_vector]
        logger.info("test_query_vector_passes_through_to_milvus 完成")

    # 方法作用：验证外部向量执行失败时回退文本编码路径。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_query_vector_error_falls_back_to_text(self, monkeypatch) -> None:
        """服务端报错必须回退 _embed 编码并重试，请求最终成功。"""
        logger.debug("test_query_vector_error_falls_back_to_text 入口")
        # Arrange
        encode = MagicMock(return_value=[[0.1] * 384])
        collection = MagicMock()
        collection.search.side_effect = [RuntimeError("dimension mismatch"), [[]]]
        store = self._store(monkeypatch, collection, encode)

        # Act
        result = await store.search("查询", top_k=3, query_vector=[0.5] * 384)

        # Assert
        assert result == []
        assert collection.search.call_count == 2
        encode.assert_called_once()
        assert collection.search.call_args.kwargs["data"] == [[0.1] * 384]
        logger.info("test_query_vector_error_falls_back_to_text 完成")

    # 方法作用：验证维度不匹配时直接回退文本编码路径。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_dimension_mismatch_falls_back_to_text(self, monkeypatch) -> None:
        """非 384 维向量不得触达 Milvus，必须回退文本编码。"""
        logger.debug("test_dimension_mismatch_falls_back_to_text 入口")
        # Arrange
        encode = MagicMock(return_value=[[0.1] * 384])
        collection = MagicMock()
        collection.search.return_value = [[]]
        store = self._store(monkeypatch, collection, encode)

        # Act
        result = await store.search("查询", top_k=3, query_vector=[0.1, 0.2])

        # Assert
        assert result == []
        encode.assert_called_once()
        assert collection.search.call_count == 1
        assert collection.search.call_args.kwargs["data"] == [[0.1] * 384]
        logger.info("test_dimension_mismatch_falls_back_to_text 完成")

    # 方法作用：验证 embed_query 复用内部批量编码接口。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_embed_query_reuses_internal_encoding(self, monkeypatch) -> None:
        """embed_query 必须复用 _embed 的批量接口并取回首元素。"""
        logger.debug("test_embed_query_reuses_internal_encoding 入口")
        # Arrange
        from src.memory.vector_store_milvus import MilvusVectorStore

        encode = MagicMock(return_value=[[0.3, 0.4]])
        store = MilvusVectorStore()
        monkeypatch.setattr(store, "_get_embed_fn", AsyncMock(return_value=encode))

        # Act / Assert
        assert await store.embed_query("文本") == [0.3, 0.4]
        encode.assert_called_once_with(["文本"])
        logger.info("test_embed_query_reuses_internal_encoding 完成")

    # 方法作用：验证编码失败时 embed_query 返回 None 不抛异常。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_embed_query_returns_none_on_failure(self, monkeypatch) -> None:
        """编码异常必须被收敛为 None（调用方回退文本检索）。"""
        logger.debug("test_embed_query_returns_none_on_failure 入口")
        # Arrange
        from src.memory.vector_store_milvus import MilvusVectorStore

        encode = MagicMock(side_effect=RuntimeError("model broken"))
        store = MilvusVectorStore()
        monkeypatch.setattr(store, "_get_embed_fn", AsyncMock(return_value=encode))

        # Act / Assert
        assert await store.embed_query("文本") is None
        logger.info("test_embed_query_returns_none_on_failure 完成")

    # 方法作用：验证 Milvus 指纹包含配置的模型路径与维度。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    def test_embedding_fingerprint_contains_model_and_dim(self, monkeypatch) -> None:
        """指纹必须反映当前配置的嵌入模型路径与 384 维。"""
        logger.debug("test_embedding_fingerprint_contains_model_and_dim 入口")
        # Arrange
        import src.memory.vector_store_milvus as module

        monkeypatch.setattr(
            module,
            "get_settings",
            lambda: SimpleNamespace(embedding_model_path="fake-model"),
        )
        store = module.MilvusVectorStore()

        # Act / Assert
        assert store.embedding_fingerprint() == "milvus:fake-model:384"
        logger.info("test_embedding_fingerprint_contains_model_and_dim 完成")


class _ReuseRecordingStore:
    """记录 embed_query 编码次数与 search 收到的 query_vector 的替身后端。"""

    # 方法作用：初始化记录容器。
    # Args: self - 当前替身。
    # Returns: 无返回值。
    def __init__(self) -> None:
        self.encode_count = 0
        self.search_vectors: list[list[float] | None] = []
        self.search_filters: list[dict[str, Any]] = []

    # 方法作用：返回稳定指纹。
    # Args: self - 当前替身。
    # Returns: 指纹字符串。
    def embedding_fingerprint(self) -> str:
        return "reuse-recording-store"

    # 方法作用：编码查询文本并计数。
    # Args: self - 当前替身；text - 查询文本。
    # Returns: 固定 384 维向量。
    async def embed_query(self, text: str) -> list[float] | None:
        self.encode_count += 1
        return [0.7] * 384

    # 方法作用：记录本次检索收到的 query_vector 与 filters。
    # Args: self - 当前替身；query/top_k/filters/query_vector - 检索参数。
    # Returns: 空结果列表。
    async def search(self, query: str, top_k: int = 5,
                     filters: dict[str, Any] | None = None, *,
                     query_vector: list[float] | None = None) -> list[VectorSearchResult]:
        self.search_vectors.append(query_vector)
        self.search_filters.append(dict(filters or {}))
        return []


class _FailingEmbedStore:
    """embed_query 始终失败的替身后端，用于验证回退文本检索。"""

    # 方法作用：返回稳定指纹。
    # Args: self - 当前替身。
    # Returns: 指纹字符串。
    def embedding_fingerprint(self) -> str:
        return "failing-embed-store"

    # 方法作用：始终抛出编码异常。
    # Args: self - 当前替身；text - 查询文本。
    # Returns: 无返回值，始终抛出 RuntimeError。
    async def embed_query(self, text: str) -> list[float] | None:
        raise RuntimeError("编码失败")

    # 方法作用：记录文本检索路径收到的 query_vector。
    # Args: self - 当前替身；query/top_k/filters/query_vector - 检索参数。
    # Returns: 空结果列表。
    async def search(self, query: str, top_k: int = 5,
                     filters: dict[str, Any] | None = None, *,
                     query_vector: list[float] | None = None) -> list[VectorSearchResult]:
        assert query_vector is None, "编码失败时不得向 search 传递外部向量"
        return []


class TestLongTermStoreQueryVectorReuse:
    """覆盖 LongTermMemoryStore.search 三范围循环共用一次编码。"""

    # 方法作用：验证三个可见范围共用同一向量对象且只编码一次。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_three_scopes_share_single_encoded_vector(self) -> None:
        """编码计数必须为 1，且三次 search 收到同一个向量对象。"""
        logger.debug("test_three_scopes_share_single_encoded_vector 入口")
        # Arrange
        from src.memory.long_term_store import LongTermMemoryStore
        from src.security.tenant_policy import RequestIdentity, TenantPolicy

        vector_store = _ReuseRecordingStore()
        store = LongTermMemoryStore(vector_store=vector_store, policy=TenantPolicy(True))
        identity = RequestIdentity(tenant_id=4, user_id=7, role="analyst")

        # Act
        memories = await store.search("查询", identity=identity, top_k=5)

        # Assert
        assert memories == []
        assert vector_store.encode_count == 1
        assert len(vector_store.search_vectors) == 3
        assert all(vector is vector_store.search_vectors[0]
                   for vector in vector_store.search_vectors)
        assert all(vector == [0.7] * 384 for vector in vector_store.search_vectors)
        assert vector_store.search_filters == [
            {"resource_kind": "long_term_memory", "visibility": "system"},
            {"resource_kind": "long_term_memory", "visibility": "tenant", "tenant_id": 4},
            {
                "resource_kind": "long_term_memory",
                "visibility": "private",
                "tenant_id": 4,
                "owner_user_id": 7,
            },
        ]
        logger.info("test_three_scopes_share_single_encoded_vector 完成")

    # 方法作用：验证旧后端缺少 embed_query 时保持原有调用形态。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_legacy_store_without_embed_query_keeps_text_path(self) -> None:
        """无 embed_query 的后端不得收到 query_vector 关键字参数。"""
        logger.debug("test_legacy_store_without_embed_query_keeps_text_path 入口")
        # Arrange
        from src.memory.long_term_store import LongTermMemoryStore
        from src.security.tenant_policy import RequestIdentity, TenantPolicy

        search = AsyncMock(return_value=[])
        vector_store = SimpleNamespace(search=search)
        store = LongTermMemoryStore(vector_store=vector_store, policy=TenantPolicy(True))

        # Act
        memories = await store.search(
            "查询",
            identity=RequestIdentity(tenant_id=4, user_id=7, role="analyst"),
        )

        # Assert
        assert memories == []
        assert search.await_count == 3
        for call in search.await_args_list:
            assert "query_vector" not in call.kwargs
        logger.info("test_legacy_store_without_embed_query_keeps_text_path 完成")

    # 方法作用：验证编码失败时回退文本检索且请求成功。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_embed_failure_falls_back_to_text_path(self) -> None:
        """embed_query 抛异常不得让记忆检索失败，只降级为文本路径。"""
        logger.debug("test_embed_failure_falls_back_to_text_path 入口")
        # Arrange
        from src.memory.long_term_store import LongTermMemoryStore
        from src.security.tenant_policy import RequestIdentity, TenantPolicy

        store = LongTermMemoryStore(
            vector_store=_FailingEmbedStore(),
            policy=TenantPolicy(True),
        )

        # Act
        memories = await store.search(
            "查询",
            identity=RequestIdentity(tenant_id=4, user_id=7, role="analyst"),
        )

        # Assert
        assert memories == []
        logger.info("test_embed_failure_falls_back_to_text_path 完成")
