"""请求级 Embedding 复用缓存（spec/62 §4.3）单元测试。"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from src.memory.embedding_cache import (
    embed_query_cached,
    get_request_embedding_stats,
    request_embedding_scope,
)

logger = logging.getLogger(__name__)


class FakeEmbeddingStore:
    """记录编码调用次数并按预设行为返回的替身后端。

    behaviors：每次编码依次弹出的行为；元素为异常实例（抛出）、None（无嵌入能力）
    或向量列表（返回副本）；弹尽后返回默认向量。
    """

    # 方法作用：初始化指纹、默认向量与行为序列。
    # Args: fingerprint - 稳定指纹；vector - 默认编码结果；behaviors - 预设行为序列。
    # Returns: 无返回值。
    def __init__(
        self,
        fingerprint: str = "fake-store",
        vector: list[float] | None = None,
        behaviors: list[Any] | None = None,
    ) -> None:
        logger.debug("FakeEmbeddingStore.__init__ 入口", fingerprint=fingerprint)
        self.fingerprint_value = fingerprint
        self.vector = vector if vector is not None else [0.1, 0.2]
        self.behaviors = list(behaviors or [])
        self.encode_count = 0
        logger.info("FakeEmbeddingStore.__init__ 完成")

    # 方法作用：返回稳定指纹，作为请求级缓存键前缀。
    # Args: self - 当前替身。
    # Returns: 指纹字符串。
    def embedding_fingerprint(self) -> str:
        return self.fingerprint_value

    # 方法作用：按预设行为编码，并记录调用次数。
    # Args: self - 当前替身；text - 查询文本。
    # Returns: 向量或 None。
    async def embed_query(self, text: str) -> list[float] | None:
        self.encode_count += 1
        await asyncio.sleep(0)  # 让出事件循环，模拟真实编码的异步边界
        if self.behaviors:
            behavior = self.behaviors.pop(0)
            if isinstance(behavior, BaseException):
                raise behavior
            if behavior is None:
                return None
            return list(behavior)
        return list(self.vector)


class TestRequestEmbeddingCache:
    """覆盖请求级 Embedding 缓存的透传、复用、并发去重、失败与取消语义。"""

    # 方法作用：验证无请求作用域时透传后端且不缓存。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_without_scope_passes_through_without_cache(self) -> None:
        """作用域外每次调用都真实编码，统计入口返回空 dict。"""
        logger.debug("test_without_scope_passes_through_without_cache 入口")
        # Arrange
        store = FakeEmbeddingStore()

        # Act
        first = await embed_query_cached(store, "无作用域文本")
        second = await embed_query_cached(store, "无作用域文本")

        # Assert
        assert first == [0.1, 0.2]
        assert second == [0.1, 0.2]
        assert first is not second
        assert store.encode_count == 2
        assert get_request_embedding_stats() == {}
        logger.info("test_without_scope_passes_through_without_cache 完成")

    # 方法作用：验证作用域内同文本两次调用只编码一次。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_same_text_within_scope_encodes_once(self) -> None:
        """第二次调用命中缓存并返回同一个向量对象。"""
        logger.debug("test_same_text_within_scope_encodes_once 入口")
        # Arrange
        store = FakeEmbeddingStore()

        # Act
        async with request_embedding_scope() as stats:
            first = await embed_query_cached(store, "复用文本")
            second = await embed_query_cached(store, "复用文本")

        # Assert
        assert first == [0.1, 0.2]
        assert second is first
        assert store.encode_count == 1
        assert stats.encode_calls == 1
        assert stats.reuse_hits == 1
        logger.info("test_same_text_within_scope_encodes_once 完成")

    # 方法作用：验证不同指纹的同文本不互相复用。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_different_fingerprint_does_not_share(self) -> None:
        """不同模型配置的后端在同一作用域内必须各自编码。"""
        logger.debug("test_different_fingerprint_does_not_share 入口")
        # Arrange
        store_a = FakeEmbeddingStore(fingerprint="store-a")
        store_b = FakeEmbeddingStore(fingerprint="store-b")

        # Act
        async with request_embedding_scope() as stats:
            vector_a = await embed_query_cached(store_a, "同文本")
            vector_b = await embed_query_cached(store_b, "同文本")

        # Assert
        assert vector_a == vector_b
        assert store_a.encode_count == 1
        assert store_b.encode_count == 1
        assert stats.encode_calls == 2
        assert stats.reuse_hits == 0
        logger.info("test_different_fingerprint_does_not_share 完成")

    # 方法作用：验证并发 10 个协程同文本只编码一次。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_concurrent_same_text_encodes_once(self) -> None:
        """并发同键共享同一次编码，其余调用者计入 reuse_hits。"""
        logger.debug("test_concurrent_same_text_encodes_once 入口")
        # Arrange
        store = FakeEmbeddingStore()

        # Act
        async with request_embedding_scope() as stats:
            results = await asyncio.gather(*[
                embed_query_cached(store, "并发文本") for _ in range(10)
            ])

        # Assert
        assert all(vector == [0.1, 0.2] for vector in results)
        assert store.encode_count == 1
        assert stats.encode_calls == 1
        assert stats.reuse_hits == 9
        logger.info("test_concurrent_same_text_encodes_once 完成")

    # 方法作用：验证编码异常不缓存失败结果且下次调用重新编码。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_encode_failure_not_cached_and_retry_succeeds(self) -> None:
        """第一次编码抛异常向上传播，第二次重新编码并成功。"""
        logger.debug("test_encode_failure_not_cached_and_retry_succeeds 入口")
        # Arrange
        store = FakeEmbeddingStore(behaviors=[RuntimeError("编码失败")])

        # Act
        async with request_embedding_scope() as stats:
            with pytest.raises(RuntimeError, match="编码失败"):
                await embed_query_cached(store, "失败文本")
            vector = await embed_query_cached(store, "失败文本")

        # Assert
        assert vector == [0.1, 0.2]
        assert store.encode_count == 2
        assert stats.encode_calls == 1
        assert stats.reuse_hits == 0
        logger.info("test_encode_failure_not_cached_and_retry_succeeds 完成")

    # 方法作用：验证编码任务被取消后 pending 被清理，后续调用可重新编码。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_cancelled_encode_cleans_pending_and_allows_retry(self) -> None:
        """取消首个调用后缓存无死 Future，同作用域内新调用成功。"""
        logger.debug("test_cancelled_encode_cleans_pending_and_allows_retry 入口")

        # Arrange
        started = asyncio.Event()
        release = asyncio.Event()

        # 编码挂起直到测试放行的替身后端。
        # Args: 无。
        # Returns: 见方法内返回。
        class BlockingStore:
            """编码挂起直到测试放行的替身后端。"""

            def __init__(self) -> None:
                self.encode_count = 0

            # 方法作用：返回稳定指纹。
            # Args: self - 当前替身。
            # Returns: 指纹字符串。
            def embedding_fingerprint(self) -> str:
                return "blocking-store"

            # 方法作用：挂起编码直到测试放行。
            # Args: self - 当前替身；text - 查询文本。
            # Returns: 固定向量。
            async def embed_query(self, text: str) -> list[float] | None:
                self.encode_count += 1
                started.set()
                await release.wait()
                return [0.3, 0.4]

        store = BlockingStore()

        # Act
        async with request_embedding_scope() as stats:
            task = asyncio.create_task(embed_query_cached(store, "取消文本"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # 取消后 pending 已清理：同作用域内的新调用可重新编码成功。
            release.set()
            vector = await asyncio.wait_for(embed_query_cached(store, "取消文本"), timeout=2)

        # Assert
        assert vector == [0.3, 0.4]
        assert store.encode_count == 2
        assert stats.encode_calls == 1
        assert stats.reuse_hits == 0
        logger.info("test_cancelled_encode_cleans_pending_and_allows_retry 完成")

    # 方法作用：验证 embed_query 返回 None 时不缓存且计入 fallback。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_none_result_passes_through_without_cache(self) -> None:
        """后端无嵌入能力时每次调用透传 None 并累计 fallback_count。"""
        logger.debug("test_none_result_passes_through_without_cache 入口")
        # Arrange
        store = FakeEmbeddingStore(behaviors=[None, None])

        # Act
        async with request_embedding_scope() as stats:
            first = await embed_query_cached(store, "无能力文本")
            second = await embed_query_cached(store, "无能力文本")

        # Assert
        assert first is None
        assert second is None
        assert store.encode_count == 2
        assert stats.encode_calls == 2
        assert stats.fallback_count == 2
        assert stats.reuse_hits == 0
        logger.info("test_none_result_passes_through_without_cache 完成")

    # 方法作用：验证缺少 embed_query 的旧后端直接返回 None。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_store_without_embed_query_returns_none(self) -> None:
        """旧后端无 embed_query 属性时维持调用方文本检索路径。"""
        logger.debug("test_store_without_embed_query_returns_none 入口")
        # Arrange
        store = SimpleNamespace()

        # Act / Assert
        assert await embed_query_cached(store, "旧后端文本") is None
        logger.info("test_store_without_embed_query_returns_none 完成")

    # 方法作用：验证统计数值与 get_request_embedding_stats 的浮点快照一致。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_stats_track_encode_and_reuse(self) -> None:
        """encode_calls、reuse_hits 与 encode_time_ms 必须如实反映编码与命中。"""
        logger.debug("test_stats_track_encode_and_reuse 入口")
        # Arrange
        store = FakeEmbeddingStore()

        # Act
        async with request_embedding_scope() as stats:
            await embed_query_cached(store, "统计文本")
            await embed_query_cached(store, "统计文本")
            snapshot = get_request_embedding_stats()

        # Assert
        assert stats.encode_calls == 1
        assert stats.reuse_hits == 1
        assert stats.encode_time_ms >= 0.0
        assert stats.fallback_count == 0
        assert snapshot["encode_calls"] == 1.0
        assert snapshot["reuse_hits"] == 1.0
        assert snapshot["fallback_count"] == 0.0
        assert snapshot["encode_time_ms"] == pytest.approx(stats.encode_time_ms)
        logger.info("test_stats_track_encode_and_reuse 完成")

    # 方法作用：验证作用域退出后缓存与统计被丢弃。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_scope_exit_clears_cache(self) -> None:
        """新作用域必须重新编码，且作用域外统计入口返回空 dict。"""
        logger.debug("test_scope_exit_clears_cache 入口")
        # Arrange
        store = FakeEmbeddingStore()

        # Act
        async with request_embedding_scope() as first_stats:
            await embed_query_cached(store, "退出文本")
        async with request_embedding_scope() as second_stats:
            await embed_query_cached(store, "退出文本")

        # Assert
        assert first_stats.encode_calls == 1
        assert second_stats.encode_calls == 1
        assert second_stats.reuse_hits == 0
        assert store.encode_count == 2
        assert get_request_embedding_stats() == {}
        logger.info("test_scope_exit_clears_cache 完成")

    # 方法作用：验证嵌套作用域复用最外层状态而非重复创建。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_nested_scope_reuses_outer_state(self) -> None:
        """嵌套进入时共享外层缓存与统计，同文本不重复编码。"""
        logger.debug("test_nested_scope_reuses_outer_state 入口")
        # Arrange
        store = FakeEmbeddingStore()

        # Act
        async with request_embedding_scope() as outer_stats:
            outer_object = outer_stats
            await embed_query_cached(store, "外层文本")
            async with request_embedding_scope() as inner_stats:
                # 嵌套作用域透出的是最外层统计对象。
                assert inner_stats is outer_object
                second = await embed_query_cached(store, "外层文本")
                third = await embed_query_cached(store, "嵌套文本")

        # Assert
        assert second is not None
        assert third is not None
        assert store.encode_count == 2
        assert outer_stats.encode_calls == 2
        assert outer_stats.reuse_hits == 1
        assert get_request_embedding_stats() == {}
        logger.info("test_nested_scope_reuses_outer_state 完成")

    # 方法作用：验证嵌套作用域退出不清空最外层缓存。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_nested_scope_exit_keeps_outer_cache(self) -> None:
        """内层退出后外层继续命中缓存，只有最外层退出才清理。"""
        logger.debug("test_nested_scope_exit_keeps_outer_cache 入口")
        # Arrange
        store = FakeEmbeddingStore()

        # Act
        async with request_embedding_scope() as outer_stats:
            async with request_embedding_scope():
                await embed_query_cached(store, "嵌套退出文本")
            # 内层已退出：外层仍应命中缓存。
            vector = await embed_query_cached(store, "嵌套退出文本")

        # Assert
        assert vector == [0.1, 0.2]
        assert store.encode_count == 1
        assert outer_stats.encode_calls == 1
        assert outer_stats.reuse_hits == 1
        assert get_request_embedding_stats() == {}
        logger.info("test_nested_scope_exit_keeps_outer_cache 完成")

    # 方法作用：验证整个请求作用域被取消后无悬挂状态，新请求可正常编码。
    # Args: self - pytest 测试类实例。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_cancelled_request_scope_leaves_no_dangling_state(self) -> None:
        """取消请求任务后 ContextVar 复位、pending 清理，后续新请求重新编码成功。"""
        logger.debug("test_cancelled_request_scope_leaves_no_dangling_state 入口")

        # Arrange
        started = asyncio.Event()
        release = asyncio.Event()

        # 编码挂起直到测试放行的替身后端。
        # Args: 无。
        # Returns: 见方法内返回。
        class BlockingStore:
            """编码挂起直到测试放行的替身后端。"""

            def __init__(self) -> None:
                self.encode_count = 0

            # 方法作用：返回稳定指纹。
            # Args: self - 当前替身。
            # Returns: 指纹字符串。
            def embedding_fingerprint(self) -> str:
                return "blocking-store"

            # 方法作用：挂起编码直到测试放行。
            # Args: self - 当前替身；text - 查询文本。
            # Returns: 固定向量。
            async def embed_query(self, text: str) -> list[float] | None:
                self.encode_count += 1
                started.set()
                await release.wait()
                return [0.3, 0.4]

        store = BlockingStore()

        # 模拟一次业务请求：在任务内进入作用域并触发编码。
        # Args: 无。
        # Returns: 无返回值。
        async def request_task() -> None:
            async with request_embedding_scope():
                await embed_query_cached(store, "取消请求文本")

        # Act
        task = asyncio.create_task(request_task())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Assert：取消后作用域已随异常路径退出，无悬挂状态。
        assert get_request_embedding_stats() == {}
        # 后续新请求不继承任何缓存，可正常重新编码。
        release.set()
        async with request_embedding_scope() as new_stats:
            vector = await embed_query_cached(store, "取消请求文本")
        assert vector == [0.3, 0.4]
        assert store.encode_count == 2
        assert new_stats.encode_calls == 1
        assert new_stats.reuse_hits == 0
        logger.info("test_cancelled_request_scope_leaves_no_dangling_state 完成")
