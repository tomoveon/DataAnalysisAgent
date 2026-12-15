"""ChromaDB 适配器 — 封装现有 chromadb.Collection，实现 VectorStore 接口。

兼容已有 ChromaDB 数据，不破坏现有行为。
所有写操作通过 asyncio.Lock 保护，防止 ChromaDB SQLite 后端并发冲突。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from src.logging_config import get_logger
from src.memory.vector_store import (
    MetadataFilters,
    VectorEntry,
    VectorSearchResult,
    VectorStore,
    normalize_metadata_filters,
)

logger = get_logger(__name__)


class ChromaVectorStore(VectorStore):
    """ChromaDB 适配器，封装现有 chromadb.Collection。

    写入操作使用 asyncio.Lock 保护（ChromaDB SQLite 后端不支持并发写）。
    embedding 参数可选——若不传则使用 ChromaDB 内置的 embedding_function。
    """

    def __init__(self, collection, embedding_fn=None, *, client=None):
        """初始化适配器。

        Args:
            collection: chromadb.Collection 实例
            embedding_fn: 可选的嵌入函数 callable(text) → list[float]
        """
        logger.debug(
            "ChromaVectorStore.__init__ 入口",
            has_collection=collection is not None,
            owns_client=client is not None,
        )
        self._col = collection
        self._embed = embedding_fn
        self._client = client
        self._write_lock = asyncio.Lock()
        logger.info("ChromaVectorStore.__init__ 完成", owns_client=client is not None)

    # 方法作用：从应用配置创建自有 ChromaDB 客户端和 Collection。
    # Args: settings - 包含持久化目录、Collection 名和嵌入模型路径的配置。
    # Returns: 初始化完成的 ChromaVectorStore。
    @classmethod
    async def create(cls, settings: Any) -> "ChromaVectorStore":
        logger.debug(
            "创建 ChromaVectorStore 入口",
            path=settings.chroma_persist_dir,
            collection=settings.chroma_collection_name,
        )
        try:
            result = await asyncio.to_thread(cls._create_sync, settings)
        except Exception as exc:
            logger.error("创建 ChromaVectorStore 失败", error=str(exc), exc_info=True)
            raise
        logger.info(
            "创建 ChromaVectorStore 完成",
            path=settings.chroma_persist_dir,
            collection=settings.chroma_collection_name,
        )
        return result

    # 方法作用：在线程中完成 ChromaDB 同步客户端和 Collection 初始化。
    # Args: settings - ChromaDB 与嵌入模型配置。
    # Returns: 初始化完成的 ChromaVectorStore。
    @classmethod
    def _create_sync(cls, settings: Any) -> "ChromaVectorStore":
        logger.debug("同步创建 ChromaVectorStore 入口")
        try:
            import chromadb

            embedding_function = cls._create_embedding_function(settings)
            client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
            collection = client.get_or_create_collection(
                name=settings.chroma_collection_name,
                embedding_function=embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            result = cls(collection, client=client)
        except Exception as exc:
            logger.error("同步创建 ChromaVectorStore 失败", error=str(exc), exc_info=True)
            raise
        logger.info("同步创建 ChromaVectorStore 完成")
        return result

    # 方法作用：校验本地模型目录并创建 ChromaDB 嵌入函数。
    # Args: settings - 包含 embedding_model_path 的应用配置。
    # Returns: ONNXMiniLM_L6_V2 兼容嵌入函数。
    @staticmethod
    def _create_embedding_function(settings: Any):
        model_dir = str(getattr(settings, "embedding_model_path", "") or "")
        logger.debug("创建 Chroma 嵌入函数入口", configured=bool(model_dir))
        try:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

            if not model_dir:
                result = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
                logger.info("创建 Chroma 嵌入函数完成", source="default_cache")
                return result

            model_path = Path(model_dir)
            if not model_path.exists():
                raise FileNotFoundError(f"嵌入模型路径不存在: {model_dir}")
            onnx_dir = model_path / "onnx"
            search_dir = onnx_dir if onnx_dir.exists() else model_path
            required = [
                "config.json",
                "model.onnx",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "vocab.txt",
            ]
            missing = [name for name in required if not (search_dir / name).exists()]
            if missing:
                raise FileNotFoundError(f"嵌入模型目录缺少文件: {missing}")

            class _LocalModelEmbeddingFunction(ONNXMiniLM_L6_V2):
                """把 ChromaDB ONNX 模型读取目录固定到已校验的本地路径。"""

                DOWNLOAD_PATH = str(model_path)
                EXTRACTED_FOLDER_NAME = "onnx" if onnx_dir.exists() else ""

            result = _LocalModelEmbeddingFunction(
                preferred_providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            logger.error("创建 Chroma 嵌入函数失败", error=str(exc), exc_info=True)
            raise
        logger.info("创建 Chroma 嵌入函数完成", source="configured_path")
        return result

    # 方法作用：释放本实例持有的 ChromaDB 引用并使健康检查失败。
    # Args: self - 当前 ChromaVectorStore。
    # Returns: 无返回值。
    async def close(self) -> None:
        logger.debug("关闭 ChromaVectorStore 入口", owns_client=self._client is not None)
        self._col = None
        self._client = None
        self._embed = None
        logger.info("关闭 ChromaVectorStore 完成")

    # ── 检索 ──

    async def search(self, query: str, top_k: int = 5,
                     filters: MetadataFilters | None = None, *,
                     query_vector: list[float] | None = None) -> list[VectorSearchResult]:
        """语义向量搜索。

        Args:
            query: 搜索查询文本
            top_k: 返回结果数上限（内部限制 ≤50）
            filters: metadata 精确过滤条件
            query_vector: 可选的外部查询向量；非 None 时跳过文本编码直接用该向量，
                Chroma 检索失败（如维度不符）时记录 warning 并回退文本编码路径，
                保证请求成功

        Returns: VectorSearchResult 列表，按 score 降序
        """
        top_k = min(top_k, 50)
        where = _build_where(filters)
        if query_vector is not None:
            try:
                # Chroma 与 embedding 都是同步实现：offload 到线程，避免阻塞事件循环并让超时可控。
                raw = await asyncio.to_thread(self._query_sync, query, top_k, where, query_vector)
                return _parse_results(raw)
            except Exception as exc:
                logger.warning(
                    "Chroma 外部查询向量检索失败，回退文本编码路径",
                    fallback=True,
                    vector_dim=len(query_vector),
                    error=str(exc),
                )
        raw = await asyncio.to_thread(self._query_sync, query, top_k, where, None)
        return _parse_results(raw)

    # 方法作用：在线程中执行同步向量查询，保持事件循环可响应取消与超时。
    # Args: self - 当前 ChromaVectorStore；query - 查询文本；top_k - 结果数量；where - 已构造过滤条件；query_vector - 外部查询向量，None 时走文本编码路径。
    # Returns: Chroma 原始查询结果。
    def _query_sync(self, query: str, top_k: int, where: Any,
                    query_vector: list[float] | None = None) -> Any:
        if query_vector is not None:
            # Chroma 原生支持显式查询向量，跳过文本编码。
            return self._col.query(query_embeddings=[query_vector], n_results=top_k, where=where)
        if self._embed:
            emb = self._embed(query)
            return self._col.query(query_embeddings=[emb], n_results=top_k, where=where)
        return self._col.query(query_texts=[query], n_results=top_k, where=where)

    # 方法作用：用当前生效的嵌入函数编码查询文本，供请求级向量复用。
    # Args: self - 当前 ChromaVectorStore；text - 查询文本。
    # Returns: 嵌入向量；无嵌入能力或编码失败时返回 None（调用方回退文本检索），不抛异常。
    async def embed_query(self, text: str) -> list[float] | None:
        if self._embed is not None:
            try:
                # 编码在线程中执行，保持事件循环不被阻塞。
                return await asyncio.to_thread(self._embed, text)
            except Exception as exc:
                logger.warning(
                    "Chroma 注入嵌入函数编码失败，调用方回退文本检索",
                    fallback=True,
                    text_length=len(text),
                    error=str(exc),
                )
                return None
        embed_fn = getattr(self._col, "_embedding_function", None)
        if embed_fn is None:
            logger.debug("Chroma Collection 未配置嵌入函数，回退文本检索", fallback=True)
            return None
        try:
            # Collection 嵌入函数接受文本列表，返回等长向量列表。
            vectors = await asyncio.to_thread(embed_fn, [text])
        except Exception as exc:
            logger.warning(
                "Chroma Collection 嵌入函数编码失败，调用方回退文本检索",
                fallback=True,
                text_length=len(text),
                error=str(exc),
            )
            return None
        if not vectors:
            logger.warning("Chroma 嵌入函数返回空结果，回退文本检索",
                           fallback=True, text_length=len(text))
            return None
        return list(vectors[0])

    # 方法作用：返回 Chroma 后端嵌入配置的稳定指纹（集合名 + 生效嵌入函数类型）。
    # Args: self - 当前 ChromaVectorStore。
    # Returns: 稳定指纹字符串，作为请求级向量缓存的键前缀。
    def embedding_fingerprint(self) -> str:
        collection_name = str(getattr(self._col, "name", "") or "unknown")
        embed = self._embed
        if embed is None:
            embed = getattr(self._col, "_embedding_function", None)
        embed_name = type(embed).__name__ if embed is not None else "none"
        return f"chroma:{collection_name}:{embed_name}"

    async def get_by_id(self, entry_id: str) -> VectorEntry | None:
        """按 ID 精确获取单条。

        Args:
            entry_id: ChromaDB 文档 ID

        Returns: 匹配的 VectorEntry，不存在返回 None
        """
        raw = await asyncio.to_thread(self._col.get, ids=[entry_id])
        ids = raw.get("ids", [])
        if not ids:
            return None
        docs = raw.get("documents", [])
        metas = raw.get("metadatas", [])
        return VectorEntry(id=ids[0],
                           content=docs[0] if docs else "",
                           metadata=metas[0] if metas else {})

    async def get_by_filter(self, filters: MetadataFilters,
                            limit: int = 100) -> list[VectorEntry]:
        """按 metadata 精确过滤，不涉及向量相似度计算。

        Args:
            filters: metadata 键值对
            limit: 返回条数上限

        Returns: 匹配的 VectorEntry 列表
        """
        where = _build_where(filters)
        raw = await asyncio.to_thread(self._col.get, where=where)
        ids = raw.get("ids", [])
        docs = raw.get("documents", [])
        metas = raw.get("metadatas", [])
        return [VectorEntry(id=ids[i],
                            content=docs[i] if i < len(docs) else "",
                            metadata=metas[i] if i < len(metas) else {})
                for i in range(min(len(ids), limit))]

    # ── 写入 ──

    async def upsert(self, entries: list[VectorEntry]) -> int:
        """批量插入或更新。

        如果 embedding 已预计算则直接传入，否则由 ChromaDB 内置 embedding_fn 计算。
        写入步骤受 _write_lock 保护。

        Args:
            entries: 待写入的条目列表

        Returns: 实际写入数

        Raises:
            ValueError: embedding 数量与 entries 数量不匹配
        """
        if not entries:
            return 0
        ids, docs, metas, embs = [], [], [], []
        for e in entries:
            ids.append(e.id)
            docs.append(e.content)
            metas.append(e.metadata)
            if e.embedding:
                embs.append(e.embedding)
        if embs and len(embs) != len(ids):
            raise ValueError(f"embeddings ({len(embs)}) != entries ({len(ids)})")
        kwargs: dict[str, Any] = {"ids": ids, "documents": docs, "metadatas": metas}
        if embs:
            kwargs["embeddings"] = embs
        async with self._write_lock:
            self._col.upsert(**kwargs)
        logger.debug("ChromaDB upsert 完成", count=len(ids))
        return len(ids)

    async def delete_by_ids(self, ids: list[str]) -> int:
        """按 ID 列表批量删除。

        Args:
            ids: 待删除的文档 ID 列表

        Returns: 实际删除数
        """
        if not ids:
            return 0
        async with self._write_lock:
            self._col.delete(ids=ids)
        return len(ids)

    async def delete_by_filter(self, filters: MetadataFilters) -> int:
        """按 metadata 过滤批量删除。

        Args:
            filters: metadata 键值对

        Returns: 实际删除数（ChromaDB 不返回精确计数，返回 -1）
        """
        where = _build_where(filters)
        if not where:
            return 0
        async with self._write_lock:
            self._col.delete(where=where)
        return -1

    # ── 管理 ──

    async def count(self, filters: MetadataFilters | None = None) -> int:
        """获取条目总数，支持按 metadata 过滤。

        Args:
            filters: 可选的 metadata 过滤条件

        Returns: 条目数量
        """
        where = _build_where(filters)
        raw = await asyncio.to_thread(
            self._col.get, where=where
        ) if where else await asyncio.to_thread(self._col.get)
        return len(raw.get("ids", []))

    async def health_check(self) -> bool:
        """连通性检查——调用 count() 验证 Collection 可用。

        Returns: True 表示可用
        """
        logger.debug("ChromaVectorStore 健康检查入口")
        try:
            await asyncio.to_thread(self._col.count)
            logger.info("ChromaVectorStore 健康检查完成", healthy=True)
            return True
        except Exception as exc:
            logger.error(
                "ChromaVectorStore 健康检查失败",
                error=str(exc),
                exc_info=True,
            )
            return False


def _build_where(filters: MetadataFilters | None) -> dict | None:
    """将 filters 字典转为 ChromaDB where 条件。

    支持 not: 前缀做不等匹配：{"not:status": "deleted"} → {"status": {"$ne": "deleted"}}

    Args:
        filters: 过滤条件 {"key": "val", "not:key": "excluded"}

    Returns: ChromaDB where 子句，无过滤返回 None
    """
    logger.debug("构建 Chroma metadata 条件入口", filter_count=len(filters or {}))
    try:
        conditions = [
            {key: {"$ne": value} if is_not else value}
            for key, is_not, value in normalize_metadata_filters(filters)
        ]
        if len(conditions) == 1:
            result = conditions[0]
        else:
            result = {"$and": conditions} if conditions else None
    except Exception as exc:
        logger.error("构建 Chroma metadata 条件失败", error=str(exc), exc_info=True)
        raise
    logger.info("构建 Chroma metadata 条件完成", condition_count=len(conditions))
    return result


def _parse_results(raw: dict) -> list[VectorSearchResult]:
    """解析 ChromaDB query() 返回的原始 dict 为 VectorSearchResult 列表。

    将 ChromaDB 距离（越小越相似）转为 score（越大越相似，0~1）。

    Args:
        raw: ChromaDB query() 返回的原始 dict

    Returns: VectorSearchResult 列表
    """
    ids = raw.get("ids", [[]])[0]
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    dists = raw.get("distances", [[]])[0]
    return [VectorSearchResult(
        id=ids[i],
        content=docs[i] if i < len(docs) else "",
        metadata=metas[i] if i < len(metas) else {},
        score=round(1.0 - min(dists[i] if i < len(dists) else 1.0, 1.0), 4),
    ) for i in range(len(ids))]
