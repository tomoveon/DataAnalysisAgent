"""请求级 Embedding 复用缓存 — 同一请求内相同文本只编码一次。

设计要点（spec/62 §4.3）：
- ContextVar 保存请求作用域，缓存键为 (embedding_fingerprint, text)；只复用向量本身，
  不复用任何检索结果，不跨请求、不跨权限范围共享。
- 无作用域时透传后端 embed_query，不缓存，避免跨请求污染。
- 嵌套进入作用域时复用最外层状态（缓存、统计与退出清理均归最外层），内层退出不清缓存。
- 并发同键共享同一 asyncio.Future：首个调用者执行编码，其余调用者等待同一结果。
- 编码失败不缓存；编码任务被取消时必须移除 pending Future，后续调用可重新编码。
- 作用域退出（含异常与取消路径）自动丢弃全部缓存条目，生命周期与请求一致，
  不做全局无界缓存。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from src.logging_config import get_logger

logger = get_logger(__name__)


class RequestEmbeddingStats(BaseModel):
    """单次请求作用域的 Embedding 编码复用统计。

    encode_calls：实际发起并完成的后端编码调用数；
    reuse_hits：命中请求级缓存或并发同键复用的次数；
    encode_time_ms：编码调用累计耗时（毫秒）；
    fallback_count：后端无嵌入能力（embed_query 返回 None）、调用方需回退文本检索的次数。
    """

    encode_calls: int = 0
    reuse_hits: int = 0
    encode_time_ms: float = 0.0
    fallback_count: int = 0


@dataclass
class _RequestEmbeddingState:
    """请求作用域内持有的向量缓存、并发去重 Future 与统计。"""

    cache: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    pending: dict[tuple[str, str], asyncio.Future[list[float] | None]] = field(
        default_factory=dict,
    )
    stats: RequestEmbeddingStats = field(default_factory=RequestEmbeddingStats)


_REQUEST_STATE: ContextVar[_RequestEmbeddingState | None] = ContextVar(
    "request_embedding_state",
    default=None,
)


# 方法作用：返回当前请求作用域的 Embedding 复用统计（供检索链路追踪）。
# Args: 无。
# Returns: 统计键值映射；不在请求作用域内时返回空 dict。
def get_request_embedding_stats() -> dict[str, float]:
    logger.debug("读取请求级 Embedding 统计入口", has_scope=_REQUEST_STATE.get() is not None)
    state = _REQUEST_STATE.get()
    if state is None:
        logger.debug("请求级 Embedding 统计完成", has_scope=False)
        return {}
    stats = state.stats
    result: dict[str, float] = {
        "encode_calls": float(stats.encode_calls),
        "reuse_hits": float(stats.reuse_hits),
        "encode_time_ms": float(stats.encode_time_ms),
        "fallback_count": float(stats.fallback_count),
    }
    logger.debug("请求级 Embedding 统计完成", has_scope=True, **result)
    return result


@asynccontextmanager
async def request_embedding_scope() -> AsyncIterator[RequestEmbeddingStats]:
    """开启请求级 Embedding 缓存作用域。

    作用域内的 embed_query_cached 调用共享同一份缓存与统计；最外层退出时丢弃全部
    缓存条目与 pending Future，保证缓存生命周期不跨请求。

    嵌套语义：已有作用域时再次进入只复用最外层状态（不重复创建、退出不清缓存、
    不重置 ContextVar），透出最外层统计对象，供嵌套调用方共享同一份计数。

    退出语义：最外层退出（含异常与取消路径）重置 ContextVar 并清空缓存与 pending
    映射；仍在飞行中的编码任务持有旧状态引用，会自行结束并落定共享 Future，等待者
    不受影响，但新调用因 ContextVar 已复位而不再加入已退出的作用域。

    Yields: 本作用域的统计对象（嵌套时为最外层统计对象），调用方可在退出后读取最终数值。
    """
    outer = _REQUEST_STATE.get()
    if outer is not None:
        # 嵌套进入：复用外层作用域，不重复创建状态，退出也不清理外层缓存。
        logger.debug("请求级 Embedding 作用域嵌套复用")
        yield outer.stats
        return
    state = _RequestEmbeddingState()
    token: Token[_RequestEmbeddingState | None] = _REQUEST_STATE.set(state)
    logger.debug("请求级 Embedding 作用域开启")
    try:
        yield state.stats
    finally:
        _REQUEST_STATE.reset(token)
        state.cache.clear()
        # pending 中的共享 Future 仍被等待者与飞行中的编码任务持有，落定后自行结束；
        # 这里只解除作用域登记，不主动取消 Future，避免向等待者注入取消后
        # 在已退出的死状态里重新编码。
        state.pending.clear()
        # 只记计数与耗时，禁止记录查询正文。
        logger.debug(
            "请求级 Embedding 作用域结束",
            encode_calls=state.stats.encode_calls,
            reuse_hits=state.stats.reuse_hits,
            encode_time_ms=round(state.stats.encode_time_ms, 3),
            fallback_count=state.stats.fallback_count,
        )


# 方法作用：编码查询文本并在请求作用域内复用同键结果；并发同键共享同一次编码。
# Args: store - 提供 embed_query / embedding_fingerprint 的向量后端（旧实现可缺省，直接透传）；text - 查询文本（不写入日志）。
# Returns: 后端编码的向量；后端无嵌入能力时返回 None，调用方回退文本检索。
# 行为说明：不在请求作用域内时直接透传后端 embed_query，不缓存、不计数，
# 与未接入本模块前的编码次数完全一致。
async def embed_query_cached(store: Any, text: str) -> list[float] | None:
    embed = getattr(store, "embed_query", None)
    if embed is None:
        # 旧后端未实现 embed_query：维持调用方原有文本检索路径。
        logger.debug("后端无 embed_query 能力", backend=type(store).__name__)
        return None

    state = _REQUEST_STATE.get()
    if state is None:
        # 无请求作用域时透传后端，不缓存，避免跨请求污染。
        return await embed(text)

    fingerprint_fn = getattr(store, "embedding_fingerprint", None)
    fingerprint = str(fingerprint_fn()) if callable(fingerprint_fn) else type(store).__name__
    key = (fingerprint, text)
    while True:
        cached = state.cache.get(key)
        if cached is not None:
            state.stats.reuse_hits += 1
            logger.debug(
                "Embedding 请求级缓存命中",
                reuse_hits=state.stats.reuse_hits,
                vector_dim=len(cached),
                text_length=len(text),
            )
            return cached
        future = state.pending.get(key)
        if future is None:
            break
        # 并发同键：等待首个调用者的编码结果，不重复发起编码。
        # shield 保护共享 Future 不被等待者自身的取消连带取消。
        try:
            vector = await asyncio.shield(future)
        except asyncio.CancelledError:
            if future.cancelled():
                # 首个调用者被取消：pending 已被其清理，本轮重试（可能接管编码）。
                continue
            raise
        state.stats.reuse_hits += 1
        logger.debug(
            "Embedding 并发同键复用完成",
            reuse_hits=state.stats.reuse_hits,
            has_vector=vector is not None,
            text_length=len(text),
        )
        return vector

    # 首个调用者路径：创建共享 Future 并执行编码。
    future: asyncio.Future[list[float] | None] = asyncio.get_running_loop().create_future()
    state.pending[key] = future
    started = time.monotonic()
    try:
        vector = await embed(text)
    except asyncio.CancelledError:
        elapsed_ms = round((time.monotonic() - started) * 1000, 3)
        # 取消残留必须清理：移除 pending 并结束共享 Future，后续调用可重新编码。
        state.pending.pop(key, None)
        if not future.done():
            future.cancel()
        logger.warning(
            "Embedding 编码被取消，请求级 pending 已清理",
            fallback=True,
            text_length=len(text),
            elapsed_ms=elapsed_ms,
        )
        raise
    except Exception as exc:
        state.pending.pop(key, None)
        if not future.done():
            future.set_exception(exc)
            future.exception()  # 显式取回，避免无等待者时产生 never-retrieved 告警
        logger.warning(
            "Embedding 编码失败，不缓存失败结果",
            error=type(exc).__name__,
            text_length=len(text),
        )
        raise
    elapsed_ms = round((time.monotonic() - started) * 1000, 3)
    state.stats.encode_calls += 1
    state.stats.encode_time_ms += elapsed_ms
    state.pending.pop(key, None)
    if vector is None:
        # 后端无嵌入能力：不缓存 None，调用方回退文本检索。
        state.stats.fallback_count += 1
        if not future.done():
            future.set_result(None)
        logger.debug(
            "后端 embed_query 返回 None，回退文本检索",
            fallback=True,
            text_length=len(text),
            elapsed_ms=elapsed_ms,
        )
        return None
    state.cache[key] = vector
    if not future.done():
        future.set_result(vector)
    logger.debug(
        "Embedding 编码完成并写入请求级缓存",
        text_length=len(text),
        vector_dim=len(vector),
        encode_calls=state.stats.encode_calls,
        elapsed_ms=elapsed_ms,
    )
    return vector
