"""BM25 稀疏检索通道：进程内倒排索引 + 标准 Okapi BM25 打分。

设计要点（对应 spec/62 §4.1）：
- 不引入外部索引设施，纯 Python 倒排索引；语料来自逐授权过滤组的
  corpus_provider，索引按作用域缓存并带版本计数，避免逐请求重建。
- 分词复用共享 ``src/knowledge/tokenizer.py``，保证查询与索引词面一致。
- 权限：检索时逐文档应用 filter_group 的 metadata 过滤（等值 + not: 前缀），
  禁止先取全局 Top-N 再过滤。
- 日志红线：只记录计数与资源 ID，不记录查询正文或文档正文。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Sequence
from typing import Any, NamedTuple, get_args

from pydantic import BaseModel, Field

from src.knowledge.retrieval_contracts import (
    Bm25Config,
    ResourceType,
    RetrievalCandidate,
)
from src.knowledge.tokenizer import tokenize
from src.logging_config import get_logger

logger = get_logger(__name__)

# 合法资源类型集合，用于把任意字符串安全映射到 RetrievalCandidate 契约。
_RESOURCE_TYPES: set[str] = set(get_args(ResourceType))

# 语料指纹内联计算的字符总量上限：超过该量级转 asyncio.to_thread，避免阻塞事件循环。
# 测量依据：CPython hashlib 的 sha256 对大缓冲吞吐约 300+ MB/s，5M 字符量级
# （约 2000 文档 × 2500 字符）单次指纹哈希约 15~20ms，远低于 50ms 阻塞护栏；
# 常规语料（≤5M 字符）内联计算毫秒级，免去线程调度开销。
_FINGERPRINT_OFFLOAD_CHAR_LIMIT = 5_000_000

# 判定"更新时间"时按顺序探测的 metadata 键，命中即视为可排序时间值。
_UPDATE_TIME_KEYS: tuple[str, ...] = (
    "updated_at",
    "update_time",
    "updated_time",
    "last_updated",
    "last_modified",
    "modified_at",
    "created_at",
    "create_time",
)


class IndexedField(BaseModel):
    """参与 BM25 索引的单个字段：字段名、原始文本与权重。

    权重建议值：表名 3.0、列名 2.5、注释 1.2、正文 1.0。词条 tf 取
    各字段 tf×字段权重之和，文档长度使用未加权 token 总数。
    """

    name: str
    text: str
    weight: float = 1.0


class IndexedDocument(BaseModel):
    """BM25 / Exact 通道共享的索引文档。

    doc_id 必须是稳定资源 ID（resource_id），融合去重依赖它；exact_keys
    供 Exact 通道做等值匹配，可带类型前缀（如 ``column:orders.order_amount``）。
    """

    doc_id: str
    resource_type: str
    title: str = ""
    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    fields: list[IndexedField] = Field(default_factory=list)
    exact_keys: list[str] = Field(default_factory=list)


# 方法作用：判断文档 metadata 是否满足 VectorStore 风格过滤字典。
# Args: metadata - 文档原始 metadata；filters - 等值 / not: 前缀过滤字典（None 视为不过滤）。
# Returns: 全部条件满足返回 True；任何条件不满足返回 False。
# 说明: 语义与 normalize_metadata_filters 的等值 + not: 一致，键与值两侧均
#       支持 "not:" 前缀（键级与值级同时出现按双重否定还原为等值）。
def metadata_matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    source = metadata or {}
    for raw_key, raw_value in filters.items():
        negate = False
        key = raw_key
        if isinstance(key, str) and key.startswith("not:") and len(key) > 4:
            negate = True
            key = key[4:]
        expected = raw_value
        if isinstance(expected, str) and expected.startswith("not:") and len(expected) > 4:
            negate = not negate
            expected = expected[4:]
        actual = source.get(key, "")
        if (str(actual) == str(expected)) == negate:
            return False
    return True


# 方法作用：把 metadata 中的标量值安全转换为 int | None（租户/所有者 ID 用）。
# Args: value - metadata 原始值（int / 数字字符串 / 其他）。
# Returns: 可解析时返回 int，否则 None；bool 视为非 ID 返回 None。
def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text and (text.isdigit() or (text[0] == "-" and text[1:].isdigit())):
            return int(text)
    return None


# 方法作用：把任意 resource_type 字符串安全映射到契约合法的资源类型。
# Args: value - IndexedDocument.resource_type 原始值。
# Returns: 合法资源类型；未识别时回退 knowledge，避免候选构造失败。
def _safe_resource_type(value: str) -> ResourceType:
    if value in _RESOURCE_TYPES:
        return value  # type: ignore[return-value]
    return "knowledge"


# 方法作用：由 IndexedDocument 构造统一 RetrievalCandidate，供 BM25 / Exact 通道复用。
# Args: doc - 来源索引文档；channel - 通道名（bm25/exact）；rank - 组内排名（从 1 开始）；
#       score - 归一化通道得分；match_reasons - 匹配原因列表。
# Returns: 携带权限与版本边界字段的候选记录。
def candidate_from_document(
    doc: IndexedDocument,
    *,
    channel: str,
    rank: int,
    score: float,
    match_reasons: list[str],
) -> RetrievalCandidate:
    metadata = dict(doc.metadata or {})
    return RetrievalCandidate(
        resource_id=doc.doc_id,
        resource_type=_safe_resource_type(doc.resource_type),
        title=doc.title,
        content=doc.content,
        metadata=metadata,
        channel_ranks={channel: rank},
        channel_scores={channel: float(score)},
        match_reasons=list(match_reasons),
        visibility=str(metadata.get("visibility", "") or ""),
        tenant_id=_coerce_int(metadata.get("tenant_id")),
        owner_user_id=_coerce_int(metadata.get("owner_user_id")),
        version=str(metadata.get("document_version", "") or ""),
    )


class Bm25Index:
    """进程内 BM25 倒排索引：支持全量重建、增量替换、删除与带过滤查询。

    打分公式（标准 Okapi BM25）：
    IDF = ln((N - df + 0.5) / (df + 0.5) + 1)；
    score = Σ IDF × (tf × (k1 + 1)) / (tf + k1 × (1 - b + b × len / avglen))。
    其中 tf 为各字段 tf×字段权重之和，len 为未加权 token 总数。
    """

    def __init__(self, config: Bm25Config) -> None:
        """初始化空索引。

        Args: config - BM25 通道参数（k1/b/top_k/max_docs）。
        Returns: 无。
        """
        self._config = config
        self._docs: dict[str, IndexedDocument] = {}
        # doc_id -> 词条加权词频（各字段 tf×权重之和）。
        self._tf: dict[str, dict[str, float]] = {}
        # doc_id -> 未加权 token 总数（文档长度）。
        self._doc_len: dict[str, int] = {}
        # term -> doc_id -> 加权词频（倒排表，df 取其长度）。
        self._postings: dict[str, dict[str, float]] = {}
        self._total_len = 0
        self._version = 0

    @property
    def version(self) -> int:
        """索引版本号：每次 rebuild 或增量变更后递增 1。"""
        return self._version

    @property
    def doc_count(self) -> int:
        """当前索引内文档数量。"""
        return len(self._docs)

    # 方法作用：清空全部内部结构（不动版本号，由调用方决定是否递增）。
    # Returns: 无。
    def _reset(self) -> None:
        self._docs.clear()
        self._tf.clear()
        self._doc_len.clear()
        self._postings.clear()
        self._total_len = 0

    # 方法作用：从倒排结构中摘除单个文档（含词条级清理）。
    # Args: doc_id - 待移除的稳定资源 ID。
    # Returns: 无。
    def _remove_internal(self, doc_id: str) -> None:
        tf_map = self._tf.pop(doc_id, None)
        doc_len = self._doc_len.pop(doc_id, 0)
        self._total_len -= doc_len
        self._docs.pop(doc_id, None)
        if not tf_map:
            return
        for term in tf_map:
            bucket = self._postings.get(term)
            if bucket is None:
                continue
            bucket.pop(doc_id, None)
            if not bucket:
                self._postings.pop(term, None)

    # 方法作用：按 metadata 更新时间实施 max_docs 上界。
    # Args: docs - 待索引文档列表。
    # Returns: 不超过 max_docs 的文档列表；有更新时间者按时间新到旧保留
    #          （同时间保持传入顺序），无更新时间者按传入顺序排在其后。
    def _apply_max_docs(self, docs: list[IndexedDocument]) -> list[IndexedDocument]:
        if len(docs) <= self._config.max_docs:
            return docs
        with_time: list[tuple[str, IndexedDocument]] = []
        without_time: list[IndexedDocument] = []
        for doc in docs:
            value: Any = None
            for key in _UPDATE_TIME_KEYS:
                candidate = (doc.metadata or {}).get(key)
                if candidate not in (None, ""):
                    value = candidate
                    break
            if value is None:
                without_time.append(doc)
            else:
                with_time.append((str(value), doc))
        # sorted 稳定：同时间值保持传入顺序，满足确定性要求。
        with_time.sort(key=lambda item: item[0], reverse=True)
        ordered = [doc for _, doc in with_time] + without_time
        logger.debug(
            "BM25 索引超出上界裁剪",
            total=len(docs),
            kept=self._config.max_docs,
        )
        return ordered[: self._config.max_docs]

    # 方法作用：写入或替换单个文档的倒排结构（不含版本号维护）。
    # Args: doc - 待索引文档；fields 为空时回退使用 title/content 作为隐式字段。
    # Returns: 无。
    def _index_doc(self, doc: IndexedDocument) -> None:
        if doc.doc_id in self._docs:
            self._remove_internal(doc.doc_id)
        fields = doc.fields
        if not fields:
            fields = [
                IndexedField(name="title", text=doc.title, weight=1.0),
                IndexedField(name="content", text=doc.content, weight=1.0),
            ]
        weighted_tf: dict[str, float] = {}
        unweighted_len = 0
        for field in fields:
            tokens = tokenize(field.text)
            unweighted_len += len(tokens)
            weight = float(field.weight)
            if weight <= 0:
                continue
            for token in tokens:
                weighted_tf[token] = weighted_tf.get(token, 0.0) + weight
        self._docs[doc.doc_id] = doc
        self._tf[doc.doc_id] = weighted_tf
        self._doc_len[doc.doc_id] = unweighted_len
        self._total_len += unweighted_len
        for term, tf in weighted_tf.items():
            self._postings.setdefault(term, {})[doc.doc_id] = tf

    def rebuild(self, docs: Sequence[IndexedDocument]) -> None:
        """全量重建索引（应用 max_docs 上界）。

        Args: docs - 该作用域的授权语料。
        Returns: 无。
        """
        selected = self._apply_max_docs(list(docs))
        self._reset()
        for doc in selected:
            self._index_doc(doc)
        self._version += 1
        logger.debug("BM25 索引重建完成", doc_count=len(selected))

    def add_or_replace(self, doc: IndexedDocument) -> None:
        """增量写入或替换单个文档（版本号递增）。

        Args: doc - 待写入文档；doc_id 相同则整体替换。
        Returns: 无。
        """
        self._index_doc(doc)
        self._version += 1
        logger.debug("BM25 索引增量更新", doc_count=len(self._docs))

    def remove_docs(self, doc_ids: Collection[str]) -> None:
        """批量删除文档并清理倒排（仅在实际删除时递增版本号）。

        Args: doc_ids - 待删除的稳定资源 ID 集合。
        Returns: 无。
        """
        removed = 0
        for doc_id in doc_ids:
            if doc_id in self._docs:
                self._remove_internal(doc_id)
                removed += 1
        if removed:
            self._version += 1
        logger.debug("BM25 索引删除完成", removed=removed, doc_count=len(self._docs))

    def clear(self) -> None:
        """清空索引（存在文档时版本号递增）。"""
        if self._docs:
            self._version += 1
        self._reset()
        logger.debug("BM25 索引清空", doc_count=0)

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[RetrievalCandidate]:
        """带 metadata 过滤的 BM25 查询（逐文档过滤，禁止先取全局 Top-N）。

        Args: query - 查询文本（与索引共用 tokenizer）；filters - 授权过滤字典；
              top_k - 返回数量上限。
        Returns: 按得分降序、同分 resource_id 升序的候选列表；归一化得分
                 （score/max_score）写入 channel_scores，命中词条（≤5）写入
                 match_reasons。
        """
        # 查询词条去重并保持出现顺序，保证打分与 match_reasons 确定性。
        seen: set[str] = set()
        query_terms: list[str] = []
        for token in tokenize(query):
            if token not in seen:
                seen.add(token)
                query_terms.append(token)
        if not query_terms or not self._docs:
            return []
        total_docs = len(self._docs)
        avg_len = self._total_len / total_docs
        if avg_len <= 0:
            return []
        k1 = self._config.k1
        b = self._config.b
        scored: list[tuple[float, str, list[tuple[float, str]]]] = []
        for doc_id, doc in self._docs.items():
            if not metadata_matches_filters(doc.metadata or {}, filters):
                continue
            tf_map = self._tf[doc_id]
            doc_len = self._doc_len[doc_id]
            score = 0.0
            hits: list[tuple[float, str]] = []
            for term in query_terms:
                tf = tf_map.get(term)
                if not tf:
                    continue
                df = len(self._postings.get(term, {}))
                idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
                contribution = idf * (tf * (k1 + 1.0)) / denom
                score += contribution
                hits.append((contribution, term))
            if score <= 0:
                continue
            scored.append((score, doc_id, hits))
        if not scored:
            return []
        # 得分降序、同分 resource_id 升序，保证排序稳定可复现。
        scored.sort(key=lambda item: (-item[0], item[1]))
        max_score = scored[0][0]
        results: list[RetrievalCandidate] = []
        for rank, (score, doc_id, hits) in enumerate(scored[: max(1, top_k)], start=1):
            doc = self._docs[doc_id]
            hits.sort(key=lambda item: (-item[0], item[1]))
            reasons = [term for _, term in hits[:5]]
            normalized = score / max_score if max_score > 0 else 0.0
            results.append(
                candidate_from_document(
                    doc,
                    channel="bm25",
                    rank=rank,
                    score=normalized,
                    match_reasons=reasons,
                )
            )
        logger.debug(
            "BM25 查询完成",
            candidates=len(results),
            doc_count=total_docs,
            term_count=len(query_terms),
        )
        return results


class _ScopeCacheEntry(NamedTuple):
    """BM25 作用域缓存条目：索引实例、语料指纹与索引配置哈希。

    fingerprint 为内容感知语料指纹；config_hash 覆盖 k1/b/max_docs——
    任一变化都会使缓存条目失效并触发重建。
    """

    index: Bm25Index
    fingerprint: str
    config_hash: str


class Bm25Retriever:
    """带作用域索引缓存的 BM25 检索器：逐授权过滤组下推并合并结果。

    缓存键为过滤组的稳定序列化；值为（索引, 语料指纹, 配置哈希）。指纹为
    内容感知 sha256(sorted(doc_id|document_version|content_hash))，其中
    content_hash 覆盖每个文档参与索引的全部文本（title + content + fields
    文本 + exact_keys），Schema 文档缺 document_version 时由 content_hash
    兜底——表名不变、字段改名等纯内容变化必然触发索引重建。指纹计算是
    O(总字符) 的哈希，在 corpus_provider 拉取后进行（拉取本身即既有每次
    检索行为，无额外全量扫描）；2000 文档 × 500 字符量级毫秒级，超过
    _FINGERPRINT_OFFLOAD_CHAR_LIMIT 时转线程池避免阻塞事件循环。指纹或
    配置哈希不变时直接复用已构建索引，变化才 rebuild：重建在新索引对象上
    进行，完成后一次性原子替换缓存（构建期间旧索引继续服务），失败保留
    旧索引并记录 error，不暴露不完整数据。LRU 上限 max_scopes 防无界增长。
    corpus_provider 异常向上传播，调用方按故障策略处理。
    """

    def __init__(self, config: Bm25Config, max_scopes: int = 32) -> None:
        """初始化检索器。

        Args: config - BM25 通道参数；max_scopes - 索引缓存 LRU 上限。
        Returns: 无。
        """
        self._config = config
        self._max_scopes = max(1, max_scopes)
        # 过滤组序列化 -> _ScopeCacheEntry，OrderedDict 维护 LRU 顺序。
        self._cache: OrderedDict[str, _ScopeCacheEntry] = OrderedDict()

    def invalidate(self, scope_key: str | None = None) -> None:
        """显式失效索引缓存。

        Args: scope_key - 过滤组序列化键；None 时全部失效。
        Returns: 无。
        """
        if scope_key is None:
            self._cache.clear()
            logger.debug("BM25 索引缓存全部失效")
            return
        self._cache.pop(scope_key, None)
        logger.debug("BM25 索引缓存定向失效", remaining=len(self._cache))

    # 方法作用：序列化过滤组为稳定缓存键。
    # Args: filters - 单个授权过滤组。
    # Returns: 键序规范化后的 JSON 字符串。
    @staticmethod
    def _scope_key(filters: dict[str, Any] | None) -> str:
        return json.dumps(filters or {}, sort_keys=True, ensure_ascii=False, default=str)

    # 方法作用：计算索引配置哈希（k1/b/max_docs），配置变化必然产生不同哈希。
    # Args: 无（读取当前 self._config，支持配置对象被原地修改后即时生效）。
    # Returns: 配置哈希字符串。
    def _index_config_hash(self) -> str:
        payload = json.dumps(
            {
                "k1": float(self._config.k1),
                "b": float(self._config.b),
                "max_docs": int(self._config.max_docs),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # 方法作用：计算单个文档参与索引的全部文本内容哈希。
    # Args: doc - 索引文档（title + content + fields 文本 + exact_keys 全部纳入）。
    # Returns: 64 位十六进制内容哈希；任一文本变化都会改变哈希。
    @staticmethod
    def _doc_content_hash(doc: IndexedDocument) -> str:
        payload = "\x1f".join((
            doc.title,
            doc.content,
            "\x1e".join(f"{field.name}\x1d{field.text}" for field in doc.fields),
            "\x1e".join(doc.exact_keys),
        ))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # 方法作用：计算内容感知语料指纹——sha256(sorted(doc_id|document_version|content_hash))。
    # Args: docs - corpus_provider 返回的文档序列（只读）。
    # Returns: 64 位十六进制指纹。
    @staticmethod
    def _corpus_fingerprint(docs: Sequence[IndexedDocument]) -> str:
        lines = sorted(
            f"{doc.doc_id}|{(doc.metadata or {}).get('document_version', '')}"
            f"|{Bm25Retriever._doc_content_hash(doc)}"
            for doc in docs
        )
        digest = hashlib.sha256("\n".join(lines).encode("utf-8"))
        return digest.hexdigest()

    # 方法作用：估算语料参与指纹计算的字符总量，用于决定是否转线程池。
    # Args: docs - corpus_provider 返回的文档序列。
    # Returns: title/content/fields 文本/exact_keys 的总字符数。
    @staticmethod
    def _corpus_char_volume(docs: Sequence[IndexedDocument]) -> int:
        total = 0
        for doc in docs:
            total += len(doc.title) + len(doc.content) + sum(len(key) for key in doc.exact_keys)
            total += sum(len(field.text) for field in doc.fields)
        return total

    # 方法作用：按语料量级选择指纹计算位置（常规内联，超阈值转线程池）。
    # Args: docs - corpus_provider 返回的文档序列（只读）。
    # Returns: 64 位十六进制语料指纹。
    async def _resolve_fingerprint(self, docs: Sequence[IndexedDocument]) -> str:
        if self._corpus_char_volume(docs) > _FINGERPRINT_OFFLOAD_CHAR_LIMIT:
            return await asyncio.to_thread(self._corpus_fingerprint, docs)
        return self._corpus_fingerprint(docs)

    async def search(
        self,
        query: str,
        filter_groups: list[dict[str, Any]],
        corpus_provider: Callable[[dict[str, Any]], Awaitable[Sequence[IndexedDocument]]],
        top_k: int = 20,
        stats: dict[str, Any] | None = None,
    ) -> list[RetrievalCandidate]:
        """逐授权过滤组取语料并单独 BM25 查询，组内合并去重。

        每次检索都拉取语料并计算内容感知指纹（语料文本任何变化都会触发
        索引重建）；k1/b/max_docs 配置变化同样重建。

        Args: query - 查询文本；filter_groups - 授权过滤组列表；
              corpus_provider - 按过滤组产出该组授权文档的异步工厂；
              top_k - 每组及合并后的返回上限；stats - 可选统计累计字典。
        Returns: 按归一化得分降序、同分 resource_id 升序的合并候选。
        Raises: corpus_provider 抛出的异常原样向上传播（stats 记录 error）。
        """
        started = time.perf_counter()
        if stats is not None:
            stats.setdefault("bm25_build_count", 0)
            stats.setdefault("bm25_reuse_count", 0)
            stats.setdefault("bm25_doc_count", 0)
            stats.setdefault("bm25_error_count", 0)
        merged: dict[str, RetrievalCandidate] = {}
        config_hash = self._index_config_hash()
        try:
            for group_index, filters in enumerate(filter_groups):
                group_key = self._scope_key(filters)
                try:
                    # 语料以不可变快照持有：通道间共享时禁止修改。
                    docs = tuple(await corpus_provider(filters or {}))
                except Exception as exc:
                    if stats is not None:
                        stats["bm25_error_count"] = stats.get("bm25_error_count", 0) + 1
                        errors = stats.setdefault("bm25_errors", [])
                        if isinstance(errors, list):
                            errors.append(f"group_{group_index}:{type(exc).__name__}")
                    logger.error(
                        "BM25 语料获取失败",
                        group_index=group_index,
                        error_type=type(exc).__name__,
                    )
                    raise
                fingerprint = await self._resolve_fingerprint(docs)
                cached = self._cache.get(group_key)
                rebuilt = True
                if (
                    cached is not None
                    and cached.fingerprint == fingerprint
                    and cached.config_hash == config_hash
                ):
                    index = cached.index
                    self._cache.move_to_end(group_key)
                    rebuilt = False
                    if stats is not None:
                        stats["bm25_reuse_count"] = stats.get("bm25_reuse_count", 0) + 1
                else:
                    # 重建在新索引对象上进行：构建期间缓存中旧索引继续服务，
                    # 成功后一次性写入完成原子切换；失败时旧索引原样保留，
                    # 不暴露半新数据。
                    try:
                        index = Bm25Index(self._config)
                        index.rebuild(docs)
                    except Exception as exc:
                        logger.error(
                            "BM25 索引重建失败，保留旧索引",
                            group_index=group_index,
                            error_type=type(exc).__name__,
                        )
                        raise
                    self._cache[group_key] = _ScopeCacheEntry(index, fingerprint, config_hash)
                    self._cache.move_to_end(group_key)
                    while len(self._cache) > self._max_scopes:
                        self._cache.popitem(last=False)
                    if stats is not None:
                        stats["bm25_build_count"] = stats.get("bm25_build_count", 0) + 1
                if stats is not None:
                    stats["bm25_doc_count"] = stats.get("bm25_doc_count", 0) + index.doc_count
                logger.debug(
                    "BM25 分组检索",
                    group_index=group_index,
                    doc_count=index.doc_count,
                    rebuilt=rebuilt,
                    version=index.version,
                )
                for candidate in index.search(query, filters=filters, top_k=top_k):
                    existing = merged.get(candidate.resource_id)
                    if existing is None or candidate.channel_scores.get("bm25", 0.0) > existing.channel_scores.get("bm25", 0.0):
                        merged[candidate.resource_id] = candidate
        finally:
            if stats is not None:
                elapsed_ms = (time.perf_counter() - started) * 1000
                stats["bm25_latency_ms"] = stats.get("bm25_latency_ms", 0.0) + elapsed_ms
        results = sorted(
            merged.values(),
            key=lambda item: (-item.channel_scores.get("bm25", 0.0), item.resource_id),
        )
        logger.debug("BM25 检索完成", groups=len(filter_groups), hits=len(results))
        return results[: max(1, top_k)]
