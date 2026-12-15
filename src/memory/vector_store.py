"""VectorStore — 向量存储抽象层。

统一 ChromaDB / pgvector / Milvus 的检索与写入接口。
通过 config.vector_store_type 切换实现，新增向量库只需加一个实现类。
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from src.logging_config import get_logger

logger = get_logger(__name__)

type MetadataValue = str | int | float | bool
type MetadataFilters = dict[str, Any]
type NormalizedMetadataFilter = tuple[str, bool, MetadataValue]


@dataclass
class VectorEntry:
    """向量库中的一条记录。

    embedding 为 None 时由 embedding_fn 自动计算。
    """
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class VectorSearchResult:
    """语义检索的返回结果。

    score 为相似度 0~1，越大越相关。
    """
    id: str
    content: str
    metadata: dict[str, Any]
    score: float


class VectorStore(ABC):
    """向量存储抽象接口。

    实现类需覆盖全部抽象方法。
    调用方通过 get_vector_store() 工厂获取实例，
    不直接依赖具体实现。

    外部向量契约（spec/62 §4.3 请求级向量复用）：
    - search 的 query_vector 为可选关键字参数：非 None 时实现应跳过内部文本编码
      直接用该向量检索；为 None 时行为与旧版完全一致（后端自行编码 query 文本）。
    - 不支持外部向量的实现应忽略 query_vector 走文本编码路径，不得抛错；
      向量维度与集合不符或检索失败时，实现必须记录 warning（fallback=true）
      并回退文本编码路径，保证请求成功。
    - embed_query 暴露后端自身模型的编码能力，供请求级缓存复用；无嵌入能力或
      编码失败时返回 None 而不是抛异常，调用方据此回退文本检索。
    - embedding_fingerprint 标识嵌入模型配置，作为请求级向量缓存的键前缀，
      不同模型配置的向量不得互相复用。
    """

    # ── 检索 ──

    @abstractmethod
    async def search(
        self, query: str, top_k: int = 5,
        filters: MetadataFilters | None = None,
        *,
        query_vector: list[float] | None = None,
    ) -> list[VectorSearchResult]:
        """语义向量搜索，按相似度降序返回 top_k 条。

        Args:
            query: 搜索查询文本
            top_k: 返回结果数上限（内部限制 ≤50）
            filters: metadata 过滤，支持等值、not: 前缀和 {"$ne": value}
            query_vector: 可选的外部查询向量；None 时由后端自行编码 query 文本
                （与旧版行为完全一致），非 None 时跳过内部编码直接用该向量；
                不支持或维度不符时实现必须回退文本编码路径，不得让请求失败

        Returns: 相关结果列表，已按 score 降序排列
        """
        ...

    # 方法作用：用当前后端配置的嵌入模型编码查询文本，供请求级向量复用。
    # Args: text - 查询文本。
    # Returns: 后端模型编码的向量；后端无嵌入能力（如未配置模型）或编码失败时
    #   返回 None，不抛异常，调用方据此回退文本检索。
    async def embed_query(self, text: str) -> list[float] | None:
        logger.debug(
            "VectorStore 默认 embed_query 无嵌入能力",
            backend=type(self).__name__,
            text_length=len(text),
        )
        return None

    # 方法作用：返回后端嵌入模型配置的稳定指纹，作为请求级向量缓存的键前缀。
    # Args: 无。
    # Returns: 默认实现只含类名；各后端应覆写为「后端类型 + 模型路径/集合维度」，
    #   保证不同模型配置的向量不会互相复用。
    def embedding_fingerprint(self) -> str:
        return type(self).__name__

    @abstractmethod
    async def get_by_id(self, entry_id: str) -> VectorEntry | None:
        """按 ID 精确获取单条记录。

        Args:
            entry_id: ChromaDB 文档 ID

        Returns: 匹配的 VectorEntry，不存在返回 None
        """
        ...

    @abstractmethod
    async def get_by_filter(
        self, filters: MetadataFilters, limit: int = 100,
    ) -> list[VectorEntry]:
        """按 metadata 精确过滤（非语义搜索，不做向量匹配）。

        Args:
            filters: metadata 过滤，支持等值、not: 前缀和 {"$ne": value}
            limit: 返回条数上限

        Returns: 匹配的条目列表
        """
        ...

    # ── 写入 ──

    @abstractmethod
    async def upsert(self, entries: list[VectorEntry]) -> int:
        """批量插入或更新（按 ID 判断）。

        Args:
            entries: 待写入的条目列表

        Returns: 实际写入数
        """
        ...

    @abstractmethod
    async def delete_by_ids(self, ids: list[str]) -> int:
        """按 ID 列表批量删除。

        Args:
            ids: 待删除的文档 ID 列表

        Returns: 实际删除数
        """
        ...

    @abstractmethod
    async def delete_by_filter(self, filters: MetadataFilters) -> int:
        """按 metadata 过滤批量删除。

        Args:
            filters: metadata 键值对

        Returns: 实际删除数（ChromaDB 不返回精确数，返回 -1）
        """
        ...

    # ── 管理 ──

    @abstractmethod
    async def count(self, filters: MetadataFilters | None = None) -> int:
        """获取条目总数。

        Args:
            filters: 可选的 metadata 过滤条件

        Returns: 条目数量
        """
        ...


# 方法作用：把公共 metadata 过滤 DSL 规范化为后端无关条件。
# Args: filters - 等值、not: 前缀或 $ne 运算符组成的过滤字典。
# Returns: (字段名, 是否不等值, 标量值) 条件列表。
def normalize_metadata_filters(
    filters: MetadataFilters | None,
) -> list[NormalizedMetadataFilter]:
    logger.debug("规范化 metadata 过滤入口", filter_count=len(filters or {}))
    try:
        result: list[NormalizedMetadataFilter] = []
        for raw_key, raw_value in (filters or {}).items():
            if not isinstance(raw_key, str) or not raw_key:
                raise ValueError("metadata 过滤字段名必须是非空字符串")
            is_not = raw_key.startswith("not:")
            key = raw_key[4:] if is_not else raw_key
            if not key:
                raise ValueError("metadata 过滤字段名不能为空")

            value = raw_value
            if isinstance(raw_value, dict):
                if set(raw_value) != {"$ne"}:
                    raise ValueError(f"不支持的 metadata 过滤运算符: {sorted(raw_value)}")
                is_not = True
                value = raw_value["$ne"]
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"metadata 过滤值必须是标量: {key}")
            result.append((key, is_not, value))
    except Exception as exc:
        logger.error("规范化 metadata 过滤失败", error=str(exc), exc_info=True)
        raise
    logger.debug("规范化 metadata 过滤完成", condition_count=len(result))
    return result

    @abstractmethod
    async def health_check(self) -> bool:
        """连通性检查。

        Returns: True 表示可用
        """
        ...


_VECTOR_STORE_RESOURCE = "vector_store"


async def get_vector_store() -> VectorStore:
    """获取当前 AppContext 的 VectorStore。

    首次调用时按 config.vector_store_type 选择实现并初始化。
    hot reload 时通过 health_check 自动检测失效并重建。
    调用方不关心底层是 ChromaDB/pgvector/Milvus。

    Returns: VectorStore 实例
    """
    from src.app_context import get_app_context

    context = get_app_context()
    store = context.get_resource(_VECTOR_STORE_RESOURCE)
    logger.debug("获取 VectorStore 入口", existing=store is not None)
    if store is not None:
        try:
            if await store.health_check():
                logger.debug("获取 VectorStore 完成", reused=True)
                return store
        except Exception:
            logger.warning("VectorStore 健康检查失败，重建", exc_info=True)
        await context.close_resource(_VECTOR_STORE_RESOURCE)

    result = await context.get_or_create_async(
        _VECTOR_STORE_RESOURCE,
        partial(_create_configured_vector_store, context.settings),
        closer=_close_vector_store_resource,
    )
    logger.debug("获取 VectorStore 完成", reused=False, backend=type(result).__name__)
    return result


# 方法作用：按当前应用配置创建对应的 VectorStore 后端。
# Args: settings - 当前 AppContext 的应用配置。
# Returns: 初始化完成的 VectorStore 实例。
async def _create_configured_vector_store(settings: Any) -> VectorStore:
    logger.debug(
        "创建 VectorStore 入口",
        backend=getattr(settings, "vector_store_type", "chroma"),
    )
    if not settings.vector_store_abstract_enabled:
        logger.info("VectorStore 抽象层未启用，使用 ChromaDB 直连")
        result = await _create_chroma_store(settings)
        logger.info("创建 VectorStore 完成", backend=type(result).__name__)
        return result

    if settings.vector_store_type == "pgvector":
        logger.info("VectorStore 类型: pgvector")
        from src.memory.vector_store_pg import PgVectorStore
        result = await PgVectorStore.create(settings.database_url)
        logger.info("创建 VectorStore 完成", backend=type(result).__name__)
        return result

    if settings.vector_store_type == "milvus":
        logger.info("VectorStore 类型: Milvus", uri=settings.milvus_uri)
        from src.memory.vector_store_milvus import MilvusVectorStore
        result = await MilvusVectorStore.create(settings.milvus_uri)
        logger.info("创建 VectorStore 完成", backend=type(result).__name__)
        return result

    logger.info("VectorStore 类型: ChromaDB（默认）")
    result = await _create_chroma_store(settings)
    logger.info("创建 VectorStore 完成", backend=type(result).__name__)
    return result


# 方法作用：释放支持 close/aclose 的 VectorStore 资源。
# Args: store - 当前 AppContext 持有的 VectorStore。
# Returns: 无返回值。
async def _close_vector_store_resource(store: VectorStore) -> None:
    logger.debug("关闭 VectorStore 资源入口", backend=type(store).__name__)
    close = getattr(store, "aclose", None) or getattr(store, "close", None)
    if close is None:
        logger.info("关闭 VectorStore 资源完成", skipped=True)
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.error("关闭 VectorStore 资源失败", exc_info=True)
        raise
    logger.info("关闭 VectorStore 资源完成", skipped=False)


async def _create_chroma_store(settings: Any) -> VectorStore:
    """创建 ChromaDB 适配器实例。

    ChromaVectorStore 自主管理客户端、Collection 和嵌入函数，
    SchemaManager 不感知具体向量后端。

    Returns: ChromaVectorStore 实例
    """
    from src.memory.vector_store_chroma import ChromaVectorStore

    logger.debug("初始化 ChromaVectorStore 入口")
    try:
        result = await ChromaVectorStore.create(settings)
    except Exception as exc:
        logger.error("初始化 ChromaVectorStore 失败", error=str(exc), exc_info=True)
        raise
    logger.info("初始化 ChromaVectorStore 完成")
    return result
