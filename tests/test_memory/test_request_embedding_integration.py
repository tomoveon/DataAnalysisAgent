"""业务请求入口的请求级 Embedding 缓存作用域集成测试（spec/62 §4.3）。

修复前证据（隔离审查结论，并可在本文件内重复演示）：
- 业务请求路径 retrieve_schema._load_knowledge_context 会并行发起 4 路
  search_knowledge；无作用域时每路各自透传编码同一查询文本，共 4 次
  （本文件 test_business_path_without_scope_encodes_per_search 直接演示）。
- 旧后端 store.search 不支持 query_vector 触发逐范围回退时为
  4 路 × 3 个可见范围 = 12 次（本文件 test_disabled_switch_matches_legacy_behavior
  以「开关关闭 = 旧行为」形态演示）。
- hybrid 模式每路 dense 通道编码一次，无作用域同样为 4 次。
显式接入 request_embedding_scope 后同一请求只编码 1 次（4 次/12 次 → 1 次）。
除「修复前基线」用例刻意绕过路由外，其余用例一律从真实业务入口
（src/api/routes/chat.py 的非流式与 SSE 流式端点）进入，不在测试中手动建立作用域。
"""

from __future__ import annotations

import asyncio
import logging
from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tests.test_api.test_streaming_tool_round import _parse_sse, _stub_background

logger = logging.getLogger(__name__)

_TEST_QUERY = "上周销售额趋势是多少"


# 方法作用：记录每次编码文本并支持预设行为的向量库替身。
# Args: behaviors - 预设编码行为序列（异常 / None / 向量）；block - 编码挂起门闩；
#       encode_started - 编码开始信号事件。
# Returns: 无返回值。
class RecordingVectorStore:
    """记录 embed_query 调用次数的向量库替身，search 与真实后端同形。

    search(query_vector=None) 时在内部编码（旧行为形态）；携带 query_vector 时
    直接复用向量，不再编码——与真实 VectorStore 的复用契约一致。
    """

    # 方法作用：初始化行为序列与记录容器。
    # Args: behaviors - 预设行为序列；block - 编码挂起门闩；encode_started - 编码开始事件。
    # Returns: 无返回值。
    def __init__(
        self,
        behaviors: list[Any] | None = None,
        block: asyncio.Event | None = None,
        encode_started: asyncio.Event | None = None,
    ) -> None:
        self.behaviors = list(behaviors or [])
        self.block = block
        self.encode_started = encode_started
        self.encode_texts: list[str] = []

    # 方法作用：返回稳定指纹作为请求级缓存键前缀。
    # Args: self - 当前替身。
    # Returns: 指纹字符串。
    def embedding_fingerprint(self) -> str:
        return "integration-store"

    # 方法作用：记录并执行一次编码，按预设行为返回。
    # Args: self - 当前替身；text - 查询文本（只记录不落日志）。
    # Returns: 向量或 None。
    async def embed_query(self, text: str) -> list[float] | None:
        self.encode_texts.append(text)
        if self.encode_started is not None:
            self.encode_started.set()
        await asyncio.sleep(0)  # 让出事件循环，模拟真实编码异步边界
        if self.block is not None:
            await self.block.wait()
        if self.behaviors:
            behavior = self.behaviors.pop(0)
            if isinstance(behavior, BaseException):
                raise behavior
            if behavior is None:
                return None
            return list(behavior)
        return [0.1, 0.2, 0.3]

    # 方法作用：返回知识条目总数（>0 保证检索路径会执行）。
    # Args: self - 当前替身。
    # Returns: 固定条目数。
    async def count(self) -> int:
        return 3

    # 方法作用：按过滤条件执行语义检索；query_vector 为空时回退内部编码。
    # Args: self - 当前替身；query - 查询文本；top_k - 数量上限；filters - 可见范围过滤；query_vector - 请求级复用向量。
    # Returns: 与真实 VectorSearchResult 同形的替身结果列表。
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[Any]:
        if query_vector is None:
            await self.embed_query(query)
        return [
            SimpleNamespace(
                id=f"kb-{type(filters).__name__}-{id(filters)}",
                content="命中知识内容",
                score=0.9,
                metadata={
                    "category": "metric",
                    "source": "manual_doc",
                    "datasource": "demo",
                    "table_name": "orders",
                    "visibility": str((filters or {}).get("visibility", "")),
                },
            ),
        ]

    # 方法作用：混合检索 BM25/精确通道的语料拉取替身（返回空语料）。
    # Args: self - 当前替身；filters - 过滤条件；limit - 数量上限。
    # Returns: 空列表。
    async def get_by_filter(self, filters: dict[str, Any] | None = None, limit: int = 100) -> list[Any]:
        del filters, limit
        return []


# 方法作用：在 ainvoke 内调用真实 _load_knowledge_context 复现业务四路并行检索。
# Args: store - 向量库替身。
# Returns: 无返回值。
class KnowledgeWorkflow:
    """非流式业务路径替身：执行真实知识检索上下文装配。"""

    # 方法作用：初始化替身并记录作用域与检索上下文状态。
    # Args: store - 向量库替身。
    # Returns: 无返回值。
    def __init__(self, store: RecordingVectorStore) -> None:
        self.store = store
        self.scope_was_active: bool | None = None
        self.context_chars: int | None = None

    # 方法作用：执行一次业务请求的四路并行知识检索编码。
    # Args: self - 当前替身；state - 图输入状态；config - LangGraph 配置。
    # Returns: 最小成功响应。
    async def ainvoke(self, state: dict, config: dict) -> dict:
        del config
        from src.graph.nodes.retrieve_schema import _load_knowledge_context
        from src.memory.embedding_cache import _REQUEST_STATE

        self.scope_was_active = _REQUEST_STATE.get() is not None
        context = await _load_knowledge_context("demo", str(state["user_query"]))
        self.context_chars = len(context)
        return {"final_response": {"success": True}}


# 方法作用：在 ainvoke 内执行多种编码形态（并发 / 差异文本 / 失败恢复）的替身基类。
# Args: store - 向量库替身；mode - 编码形态标识。
# Returns: 无返回值。
class EncodingPlanWorkflow(KnowledgeWorkflow):
    """按 mode 在业务请求内执行指定编码计划的非流式替身。"""

    # 方法作用：初始化替身并记录执行结果。
    # Args: store - 向量库替身；mode - concurrent / different_texts / failure_recovery / timeout。
    # Returns: 无返回值。
    def __init__(self, store: RecordingVectorStore, mode: str) -> None:
        super().__init__(store)
        self.mode = mode
        self.stats_snapshot: dict[str, float] = {}
        self.vectors: list[Any] = []
        # 超时形态专用观测：超时是否发生、超时后的作用域状态。
        self.timeout_raised: bool | None = None
        self.state_after_timeout: Any = None

    # 方法作用：按计划执行编码并快照请求级统计。
    # Args: self - 当前替身；state - 图输入状态；config - LangGraph 配置。
    # Returns: 最小成功响应。
    async def ainvoke(self, state: dict, config: dict) -> dict:
        del config
        from src.memory.embedding_cache import _REQUEST_STATE, embed_query_cached, get_request_embedding_stats

        self.scope_was_active = _REQUEST_STATE.get() is not None
        query = str(state["user_query"])

        # 与 _build_dense_embedder 同形的降级包装：编码失败回退 None。
        # Args: text - 查询文本。
        # Returns: 向量或 None。
        async def encode(text: str) -> list[float] | None:
            try:
                return await embed_query_cached(self.store, text)
            except Exception:
                return None

        if self.mode == "concurrent":
            self.vectors = await asyncio.gather(*[
                encode(query) for _ in range(10)
            ])
        elif self.mode == "different_texts":
            self.vectors = [
                *(await asyncio.gather(*[encode(query) for _ in range(4)])),
                await encode("长期记忆偏好文本"),
            ]
        elif self.mode == "failure_recovery":
            self.vectors = [
                *(await asyncio.gather(*[encode(query) for _ in range(4)])),
                await encode(query),
            ]
        elif self.mode == "timeout":
            # 请求内编码超时：wait_for 取消首个编码调用，作用域缓存与 pending
            # 必须被清理，同请求内重试可重新编码成功。
            try:
                await asyncio.wait_for(encode(query), timeout=0.05)
                self.timeout_raised = False
            except (asyncio.TimeoutError, TimeoutError):
                self.timeout_raised = True
            self.state_after_timeout = _REQUEST_STATE.get()
            # 放行挂起门闩：首个编码已被取消，不影响后续编码。
            if self.store.block is not None:
                self.store.block.set()
            self.vectors = [await encode(query)]
        self.stats_snapshot = get_request_embedding_stats()
        return {"final_response": {"success": True}}


# 方法作用：在流式消费期执行四路并行编码的流式工作流替身。
# Args: store - 向量库替身。
# Returns: 无返回值。
class StreamingKnowledgeWorkflow:
    """astream_events 消费期执行真实业务编码形态的流式替身。"""

    # 方法作用：初始化替身并记录作用域状态。
    # Args: store - 向量库替身；gather_count - 并行编码路数。
    # Returns: 无返回值。
    def __init__(self, store: RecordingVectorStore, gather_count: int = 4) -> None:
        self.store = store
        self.gather_count = gather_count
        self.scope_was_active: bool | None = None

    # 方法作用：按 astream_events v2 协议产出事件并在消费期编码。
    # Args: self - 当前替身；input_state - 图输入；config - LangGraph 配置；version - 协议版本。
    # Returns: 事件异步生成器。
    async def astream_events(self, input_state: dict, config: dict, version: str = "v2") -> Any:
        del config, version
        from src.memory.embedding_cache import _REQUEST_STATE, embed_query_cached

        query = str(input_state["user_query"])
        yield {"event": "on_chain_start", "name": "prepare_turn", "run_id": "n1", "data": {}}
        self.scope_was_active = _REQUEST_STATE.get() is not None
        vectors = await asyncio.gather(*[
            embed_query_cached(self.store, query) for _ in range(self.gather_count)
        ])
        del vectors
        yield {"event": "on_chain_end", "name": "prepare_turn", "data": {"output": {}}}


# 方法作用：在流式消费期挂起在单次编码上的流式工作流替身（供取消测试）。
# Args: store - 带挂起门闩的向量库替身。
# Returns: 无返回值。
class StreamingBlockingWorkflow:
    """单路编码挂起的流式替身：取消时正好处于编码在飞状态。"""

    # 方法作用：初始化替身并记录作用域状态对象。
    # Args: store - 向量库替身。
    # Returns: 无返回值。
    def __init__(self, store: RecordingVectorStore) -> None:
        self.store = store
        self.scope_state: Any = None

    # 方法作用：产出事件并在消费期发起一次挂起编码。
    # Args: self - 当前替身；input_state - 图输入；config - LangGraph 配置；version - 协议版本。
    # Returns: 事件异步生成器。
    async def astream_events(self, input_state: dict, config: dict, version: str = "v2") -> Any:
        del config, version
        from src.memory.embedding_cache import _REQUEST_STATE, embed_query_cached

        yield {"event": "on_chain_start", "name": "prepare_turn", "run_id": "n1", "data": {}}
        self.scope_state = _REQUEST_STATE.get()
        await embed_query_cached(self.store, str(input_state["user_query"]))
        yield {"event": "on_chain_end", "name": "prepare_turn", "data": {"output": {}}}


# 方法作用：打桩检索层的身份与租户策略边界（retrieval 模块按值绑定了导入名）。
# Args: monkeypatch - pytest 补丁工具。
# Returns: 无返回值。
def _patch_retrieval_boundary(monkeypatch) -> None:
    import src.api.auth as auth
    import src.knowledge.retrieval as retrieval_module

    monkeypatch.setattr(retrieval_module, "get_current_tenant_id", lambda: 7)
    monkeypatch.setattr(retrieval_module, "get_current_user_id", lambda: 71)
    monkeypatch.setattr(
        retrieval_module,
        "get_tenant_policy",
        lambda: SimpleNamespace(
            tenant_filter=lambda tenant_id, explicit=False: {"tenant_id": tenant_id},
        ),
    )
    monkeypatch.setattr(auth, "get_current_role", lambda: "analyst")


# 方法作用：打桩向量库提供者，让业务检索使用测试替身。
# Args: monkeypatch - pytest 补丁工具；store - 向量库替身。
# Returns: 无返回值。
def _patch_vector_store(monkeypatch, store: RecordingVectorStore) -> None:
    # 方法作用：替换异步向量库工厂。
    # Args: 无。
    # Returns: 向量库替身。
    async def fake_get_vector_store() -> RecordingVectorStore:
        return store

    monkeypatch.setattr("src.memory.vector_store.get_vector_store", fake_get_vector_store)


# 方法作用：按项目 API 测试模式打桩聊天路由的配额、授权、LLM 选择与会话元数据。
# Args: monkeypatch - pytest 补丁工具；workflow - 工作流替身；store - 向量库替身。
# Returns: 无返回值。
def _patch_chat_route(monkeypatch, workflow: Any, store: RecordingVectorStore) -> None:
    import src.api.auth as auth
    import src.api.background_tasks as background_tasks
    import src.api.routes as routes_package
    import src.graph.workflow as workflow_module
    import src.memory.session_store as session_store
    from src.llm.tenant_config import TenantLLMSelection

    chat_routes = import_module("src.api.routes.chat")

    selection = TenantLLMSelection(
        tenant_id=7,
        connection_id=11,
        connection_name="primary",
        provider_code="openai",
        protocol="openai_compatible",
        model_catalog_id=21,
        model_id="gpt-4o",
        base_url="https://llm.example/v1",
        api_key="test-key",
    )
    monkeypatch.setattr(chat_routes, "_enforce_chat_request_quota", AsyncMock(return_value=None))
    monkeypatch.setattr(chat_routes, "_validated_skill_ids", lambda req: [])
    monkeypatch.setattr(chat_routes, "_resolve_chat_llm_selection", AsyncMock(return_value=selection))
    monkeypatch.setattr(
        routes_package,
        "_resolve_chat_access",
        AsyncMock(return_value={"demo": {"allowed_columns": [], "row_filter_sql": ""}}),
    )
    monkeypatch.setattr(routes_package, "_app", lambda: workflow)
    # 流式路径的 stream_analysis 在函数体内读取 workflow.app，必须一并打桩。
    monkeypatch.setattr(workflow_module, "app", workflow)

    # 方法作用：关闭测试生成的后台协程，避免访问真实 SessionStore。
    # Args: coroutine - 会话元数据协程；args/kwargs - 后台任务元数据。
    # Returns: None。
    def discard_background_task(coroutine, *args, **kwargs) -> None:
        del args, kwargs
        coroutine.close()

    monkeypatch.setattr(background_tasks, "create_background_task", discard_background_task)
    monkeypatch.setattr(
        session_store,
        "get_session_store",
        lambda: SimpleNamespace(touch=AsyncMock(), create=AsyncMock()),
    )
    monkeypatch.setattr(auth, "get_current_tenant_id", lambda: 7)
    monkeypatch.setattr(auth, "get_current_user_id", lambda: 71)
    monkeypatch.setattr(auth, "get_current_role", lambda: "analyst")
    monkeypatch.setattr(auth, "scope_thread_id", lambda value: value)
    _patch_retrieval_boundary(monkeypatch)
    _patch_vector_store(monkeypatch, store)


class TestRequestEmbeddingIntegration:
    """覆盖业务入口请求级 Embedding 作用域的建立、复用、取消与开关语义。"""

    # 方法作用：演示修复前基线——无作用域时四路检索各编码一次。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_business_path_without_scope_encodes_per_search(self, monkeypatch) -> None:
        """修复前基线：直调真实 _load_knowledge_context，4 路并行编码 4 次。

        本用例刻意绕过路由直接调用业务检索函数，用于固化「修复前 4 次」的证据；
        store 支持 query_vector 时每次 search_knowledge 透传编码一次。
        """
        logger.debug("test_business_path_without_scope_encodes_per_search 入口")
        # Arrange
        from src.graph.nodes.retrieve_schema import _load_knowledge_context

        store = RecordingVectorStore()
        _patch_retrieval_boundary(monkeypatch)
        _patch_vector_store(monkeypatch, store)

        # Act
        context = await _load_knowledge_context("demo", _TEST_QUERY)

        # Assert
        assert store.encode_texts == [_TEST_QUERY] * 4
        assert isinstance(context, str)
        logger.info(
            "test_business_path_without_scope_encodes_per_search 完成",
            encode_count=len(store.encode_texts),
        )

    # 方法作用：验证非流式业务请求内四路检索相同文本只编码一次。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_same_request_four_way_search_encodes_once(self, monkeypatch) -> None:
        """修复后：从 /chat 端点进入，4 路并行检索只编码 1 次（4 次 → 1 次）。"""
        logger.debug("test_same_request_four_way_search_encodes_once 入口")
        # Arrange
        from src.api.schemas import ChatRequest

        chat_routes = import_module("src.api.routes.chat")
        from src.memory.embedding_cache import get_request_embedding_stats

        store = RecordingVectorStore()
        workflow = KnowledgeWorkflow(store)
        _patch_chat_route(monkeypatch, workflow, store)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY,
            datasource="demo",
            session_id="session-fix",
        ))

        # Assert
        assert response.success is True
        assert workflow.scope_was_active is True
        assert store.encode_texts == [_TEST_QUERY]
        assert (workflow.context_chars or -1) >= 0
        # 请求结束后作用域已清理，统计入口归零。
        assert get_request_embedding_stats() == {}
        logger.info(
            "test_same_request_four_way_search_encodes_once 完成",
            encode_count=len(store.encode_texts),
        )

    # 方法作用：验证同一请求内不同文本独立编码。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_different_texts_encode_independently(self, monkeypatch) -> None:
        """同请求不同文本各自编码一次（encode_calls == 不同文本数）。"""
        logger.debug("test_different_texts_encode_independently 入口")
        # Arrange
        from src.api.schemas import ChatRequest

        chat_routes = import_module("src.api.routes.chat")

        store = RecordingVectorStore()
        workflow = EncodingPlanWorkflow(store, mode="different_texts")
        _patch_chat_route(monkeypatch, workflow, store)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY,
            datasource="demo",
            session_id="session-diff",
        ))

        # Assert
        assert response.success is True
        assert store.encode_texts == [_TEST_QUERY, "长期记忆偏好文本"]
        assert all(vector is not None for vector in workflow.vectors)
        assert workflow.stats_snapshot["encode_calls"] == 2.0
        assert workflow.stats_snapshot["reuse_hits"] == 3.0  # 四路并行的另外 3 路命中
        logger.info("test_different_texts_encode_independently 完成")

    # 方法作用：验证请求内并发同文本只编码一次。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_concurrent_same_text_encodes_once(self, monkeypatch) -> None:
        """请求内 10 个并发同文本调用共享同一次编码。"""
        logger.debug("test_concurrent_same_text_encodes_once 入口")
        # Arrange
        from src.api.schemas import ChatRequest

        chat_routes = import_module("src.api.routes.chat")

        store = RecordingVectorStore()
        workflow = EncodingPlanWorkflow(store, mode="concurrent")
        _patch_chat_route(monkeypatch, workflow, store)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY,
            datasource="demo",
            session_id="session-concurrent",
        ))

        # Assert
        assert response.success is True
        assert store.encode_texts == [_TEST_QUERY]
        assert all(vector == [0.1, 0.2, 0.3] for vector in workflow.vectors)
        assert workflow.stats_snapshot["encode_calls"] == 1.0
        assert workflow.stats_snapshot["reuse_hits"] == 9.0
        logger.info("test_concurrent_same_text_encodes_once 完成")

    # 方法作用：验证首次编码失败不缓存，同请求内重试成功。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_encode_failure_recovered_within_request(self, monkeypatch) -> None:
        """第一次编码抛错后同文本重新编码成功，失败结果不进入缓存。"""
        logger.debug("test_encode_failure_recovered_within_request 入口")
        # Arrange
        from src.api.schemas import ChatRequest

        chat_routes = import_module("src.api.routes.chat")

        store = RecordingVectorStore(behaviors=[RuntimeError("编码服务抖动")])
        workflow = EncodingPlanWorkflow(store, mode="failure_recovery")
        _patch_chat_route(monkeypatch, workflow, store)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY,
            datasource="demo",
            session_id="session-failure",
        ))

        # Assert
        assert response.success is True
        # 第一次编码尝试失败（1 次），同请求重试成功（1 次）：共 2 次后端调用。
        assert store.encode_texts == [_TEST_QUERY, _TEST_QUERY]
        assert workflow.vectors[:4] == [None, None, None, None]
        assert workflow.vectors[4] == [0.1, 0.2, 0.3]
        assert workflow.stats_snapshot["encode_calls"] == 1.0  # 只统计成功的编码
        logger.info("test_encode_failure_recovered_within_request 完成")

    # 方法作用：验证两个连续请求互不继承缓存。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_two_requests_do_not_share_cache(self, monkeypatch) -> None:
        """第二请求必须重新编码，作用域不跨请求共享。"""
        logger.debug("test_two_requests_do_not_share_cache 入口")
        # Arrange
        from src.api.schemas import ChatRequest

        chat_routes = import_module("src.api.routes.chat")

        store = RecordingVectorStore()
        first_workflow = KnowledgeWorkflow(store)
        second_workflow = KnowledgeWorkflow(store)
        _patch_chat_route(monkeypatch, first_workflow, store)

        # Act
        first = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-first",
        ))
        import src.api.routes as routes_package

        monkeypatch.setattr(routes_package, "_app", lambda: second_workflow)
        second = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-second",
        ))

        # Assert
        assert first.success is True
        assert second.success is True
        assert store.encode_texts == [_TEST_QUERY, _TEST_QUERY]
        assert first_workflow.scope_was_active is True
        assert second_workflow.scope_was_active is True
        logger.info("test_two_requests_do_not_share_cache 完成")

    # 方法作用：验证 SSE 流式请求作用域覆盖整个生成器消费期并在结束后清理。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_sse_scope_lives_through_generator_and_cleans_after(self, monkeypatch) -> None:
        """生成器消费完成前作用域存活（编码命中缓存），完成后统计归零且可复用。"""
        logger.debug("test_sse_scope_lives_through_generator_and_cleans_after 入口")
        # Arrange
        from src.api.schemas import ChatRequest

        chat_routes = import_module("src.api.routes.chat")
        from src.memory.embedding_cache import get_request_embedding_stats

        store = RecordingVectorStore()
        workflow = StreamingKnowledgeWorkflow(store)
        _patch_chat_route(monkeypatch, workflow, store)
        _stub_background(monkeypatch)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-sse", stream=True,
        ))
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)
        parsed = _parse_sse(chunks)
        # 消费完成后立刻发起第二个流式请求，验证作用域已随上一请求清理。
        second_store = RecordingVectorStore()
        second_workflow = StreamingKnowledgeWorkflow(second_store)
        import src.api.routes as routes_package
        import src.graph.workflow as workflow_module

        monkeypatch.setattr(routes_package, "_app", lambda: second_workflow)
        monkeypatch.setattr(workflow_module, "app", second_workflow)
        _patch_vector_store(monkeypatch, second_store)
        second_response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-sse2", stream=True,
        ))
        second_chunks = []
        async for chunk in second_response.body_iterator:
            second_chunks.append(chunk)
        second_parsed = _parse_sse(second_chunks)

        # Assert
        # _parse_sse 的 payload 自带 type 键，这里只断言末事件的类型与状态。
        assert parsed[-1][0] == "done"
        assert parsed[-1][1]["status"] == "complete"
        assert second_parsed[-1][0] == "done"
        assert second_parsed[-1][1]["status"] == "complete"
        assert workflow.scope_was_active is True
        # 第一个请求消费期内只编码 1 次；第二个流式请求重新编码，不继承缓存。
        assert store.encode_texts == [_TEST_QUERY]
        assert second_store.encode_texts == [_TEST_QUERY]
        assert get_request_embedding_stats() == {}
        logger.info("test_sse_scope_lives_through_generator_and_cleans_after 完成")

    # 方法作用：验证取消流式生成器后无悬挂 Future 且新请求可恢复。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_cancelled_stream_leaves_no_dangling_state_and_recovers(self, monkeypatch) -> None:
        """取消消费任务后缓存与 pending 清空，后续新请求重新编码成功。"""
        logger.debug("test_cancelled_stream_leaves_no_dangling_state_and_recovers 入口")
        # Arrange
        from src.api.schemas import ChatRequest

        import src.api.routes as routes_package
        chat_routes = import_module("src.api.routes.chat")

        block = asyncio.Event()
        encode_started = asyncio.Event()
        store = RecordingVectorStore(block=block, encode_started=encode_started)
        workflow = StreamingBlockingWorkflow(store)
        _patch_chat_route(monkeypatch, workflow, store)
        _stub_background(monkeypatch)

        # Act：启动流式消费任务，在编码挂起时取消。
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-cancel", stream=True,
        ))

        # 方法作用：消费流式分片直到完成或取消。
        # Args: iterator - SSE 字符串生成器。
        # Returns: 分片列表。
        async def drain(iterator: Any) -> list[str]:
            collected: list[str] = []
            async for chunk in iterator:
                collected.append(chunk)
            return collected

        consumer = asyncio.create_task(drain(response.body_iterator))
        await asyncio.wait_for(encode_started.wait(), timeout=2)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        # Assert：取消后作用域状态对象已清理，无悬挂 pending。
        assert workflow.scope_state is not None
        assert workflow.scope_state.cache == {}
        assert workflow.scope_state.pending == {}
        assert store.encode_texts == [_TEST_QUERY]  # 编码已发起但被取消
        # 恢复：放行门闩并重新发起非流式请求，应重新编码成功。
        block.set()
        recovery_store = RecordingVectorStore()
        recovery_workflow = KnowledgeWorkflow(recovery_store)
        monkeypatch.setattr(routes_package, "_app", lambda: recovery_workflow)
        _patch_vector_store(monkeypatch, recovery_store)
        recovery = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-recover",
        ))
        assert recovery.success is True
        assert recovery_store.encode_texts == [_TEST_QUERY]
        logger.info("test_cancelled_stream_leaves_no_dangling_state_and_recovers 完成")

    # 方法作用：验证开关关闭时不建作用域且编码次数与旧行为一致。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_disabled_switch_matches_legacy_behavior(self, monkeypatch) -> None:
        """retrieval_embedding_reuse_enabled=False：4 路 × 3 可见范围 = 12 次内部编码。"""
        logger.debug("test_disabled_switch_matches_legacy_behavior 入口")
        # Arrange
        from src.api.schemas import ChatRequest
        from src.config import get_settings

        chat_routes = import_module("src.api.routes.chat")

        monkeypatch.setattr(get_settings(), "retrieval_embedding_reuse_enabled", False)
        store = RecordingVectorStore()
        workflow = KnowledgeWorkflow(store)
        _patch_chat_route(monkeypatch, workflow, store)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-legacy",
        ))

        # Assert
        assert response.success is True
        # 开关关闭：不建作用域，dense_embedder 不构造，store.search 逐范围内部编码。
        assert workflow.scope_was_active is False
        assert store.encode_texts == [_TEST_QUERY] * 12
        logger.info(
            "test_disabled_switch_matches_legacy_behavior 完成",
            encode_count=len(store.encode_texts),
        )

    # 方法作用：验证 hybrid 模式下业务请求同样只编码一次。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_hybrid_mode_encodes_once_per_request(self, monkeypatch) -> None:
        """retrieval_mode=hybrid_rrf：4 路并行 dense 通道共享一次编码。"""
        logger.debug("test_hybrid_mode_encodes_once_per_request 入口")
        # Arrange
        from src.api.schemas import ChatRequest
        from src.config import get_settings

        chat_routes = import_module("src.api.routes.chat")

        monkeypatch.setattr(get_settings(), "retrieval_mode", "hybrid_rrf")
        store = RecordingVectorStore()
        workflow = KnowledgeWorkflow(store)
        _patch_chat_route(monkeypatch, workflow, store)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-hybrid",
        ))

        # Assert
        assert response.success is True
        assert workflow.scope_was_active is True
        assert store.encode_texts == [_TEST_QUERY]
        logger.info("test_hybrid_mode_encodes_once_per_request 完成")


# 方法作用：在流式消费期建立嵌套作用域的流式工作流替身（SSE 内部节点再建作用域）。
# Args: store - 向量库替身。
# Returns: 无返回值。
class NestedScopeStreamingWorkflow:
    """SSE 消费期：图执行内再次进入 request_embedding_scope 的嵌套形态替身。"""

    # 方法作用：初始化替身并准备观测容器。
    # Args: store - 向量库替身。
    # Returns: 无返回值。
    def __init__(self, store: RecordingVectorStore) -> None:
        self.store = store
        self.scope_was_active: bool | None = None
        self.outer_stats_object: Any = None
        self.nested_stats: Any = None
        self.inner_state_is_outer: bool | None = None
        self.outer_state_after_inner: Any = None
        self.vector_after_inner: Any = None
        self.stats_snapshot: dict[str, float] = {}

    # 方法作用：按 astream_events v2 协议产出事件并在消费期建立嵌套作用域。
    # Args: self - 当前替身；input_state - 图输入；config - LangGraph 配置；version - 协议版本。
    # Returns: 事件异步生成器。
    async def astream_events(self, input_state: dict, config: dict, version: str = "v2") -> Any:
        del config, version
        from src.memory.embedding_cache import (
            _REQUEST_STATE,
            embed_query_cached,
            get_request_embedding_stats,
            request_embedding_scope,
        )

        query = str(input_state["user_query"])
        yield {"event": "on_chain_start", "name": "prepare_turn", "run_id": "n1", "data": {}}
        self.scope_was_active = _REQUEST_STATE.get() is not None
        outer_state = _REQUEST_STATE.get()
        self.outer_stats_object = outer_state.stats if outer_state is not None else None
        async with request_embedding_scope() as nested_stats:
            self.nested_stats = nested_stats
            # 嵌套进入不重复创建：ContextVar 仍指向最外层状态对象。
            self.inner_state_is_outer = _REQUEST_STATE.get() is outer_state
            vectors = await asyncio.gather(*[
                embed_query_cached(self.store, query) for _ in range(4)
            ])
            del vectors
        # 内层退出后外层作用域仍存活：状态对象未变，缓存继续命中。
        self.outer_state_after_inner = _REQUEST_STATE.get()
        self.vector_after_inner = await embed_query_cached(self.store, query)
        self.stats_snapshot = get_request_embedding_stats()
        yield {"event": "on_chain_end", "name": "prepare_turn", "data": {"output": {}}}


class TestRequestEmbeddingTimeoutAndNesting:
    """补缺验收（spec/62 §4.3 收尾）：请求内编码超时清理与 SSE 内嵌套作用域语义。"""

    # 方法作用：验证请求内编码超时后缓存与 pending 清空，同请求内可重新编码。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_timeout_within_request_clears_cache_and_allows_retry(self, monkeypatch) -> None:
        """wait_for 超时取消首个编码 → cache/pending 清空 → 同请求重试成功。"""
        logger.debug("test_timeout_within_request_clears_cache_and_allows_retry 入口")
        # Arrange
        from src.api.schemas import ChatRequest
        from src.memory.embedding_cache import get_request_embedding_stats

        chat_routes = import_module("src.api.routes.chat")

        block = asyncio.Event()
        encode_started = asyncio.Event()
        store = RecordingVectorStore(block=block, encode_started=encode_started)
        workflow = EncodingPlanWorkflow(store, mode="timeout")
        _patch_chat_route(monkeypatch, workflow, store)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-timeout",
        ))

        # Assert 1：超时确实发生，且超时后作用域内缓存与 pending 均已清空。
        assert response.success is True
        assert workflow.timeout_raised is True
        assert workflow.state_after_timeout is not None
        assert workflow.state_after_timeout.cache == {}
        assert workflow.state_after_timeout.pending == {}
        # Assert 2：同请求内重试重新编码成功（后端共 2 次调用：被取消的 1 次 + 成功 1 次）。
        assert store.encode_texts == [_TEST_QUERY, _TEST_QUERY]
        assert workflow.vectors == [[0.1, 0.2, 0.3]]
        # Assert 3：统计只计成功的编码，请求结束后作用域已清理。
        assert workflow.stats_snapshot["encode_calls"] == 1.0
        assert workflow.stats_snapshot["reuse_hits"] == 0.0
        assert get_request_embedding_stats() == {}
        logger.info("test_timeout_within_request_clears_cache_and_allows_retry 完成")

    # 方法作用：验证 SSE 流式请求内嵌套作用域复用外层状态、退出不清外层缓存。
    # Args: self - pytest 测试类实例；monkeypatch - pytest 补丁工具。
    # Returns: 无返回值，断言失败时由 pytest 报告。
    async def test_nested_scope_inside_sse_reuses_outer_state(self, monkeypatch) -> None:
        """SSE 消费期内节点再建作用域：不重复创建、共享一次编码、内层退出外层存活。"""
        logger.debug("test_nested_scope_inside_sse_reuses_outer_state 入口")
        # Arrange
        from src.api.schemas import ChatRequest
        from src.memory.embedding_cache import get_request_embedding_stats

        chat_routes = import_module("src.api.routes.chat")

        store = RecordingVectorStore()
        workflow = NestedScopeStreamingWorkflow(store)
        _patch_chat_route(monkeypatch, workflow, store)
        _stub_background(monkeypatch)

        # Act
        response = await chat_routes.chat(ChatRequest(
            query=_TEST_QUERY, datasource="demo", session_id="session-nested", stream=True,
        ))
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)
        parsed = _parse_sse(chunks)

        # Assert 1：路由已建外层作用域，嵌套进入复用最外层状态与统计对象。
        assert parsed[-1][0] == "done"
        assert parsed[-1][1]["status"] == "complete"
        assert workflow.scope_was_active is True
        assert workflow.outer_stats_object is not None
        assert workflow.nested_stats is workflow.outer_stats_object
        assert workflow.inner_state_is_outer is True
        # Assert 2：4 路并行 + 内层退出后再编码共 5 次调用只编码 1 次。
        assert store.encode_texts == [_TEST_QUERY]
        assert workflow.vector_after_inner == [0.1, 0.2, 0.3]
        # Assert 3：内层退出后外层作用域仍存活（统计非空），且计数正确。
        assert workflow.outer_state_after_inner is not None
        assert workflow.stats_snapshot["encode_calls"] == 1.0
        assert workflow.stats_snapshot["reuse_hits"] == 4.0
        # Assert 4：SSE 消费完成后最外层清理，统计入口归零。
        assert get_request_embedding_stats() == {}
        logger.info("test_nested_scope_inside_sse_reuses_outer_state 完成")
