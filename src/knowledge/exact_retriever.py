"""精确匹配通道：查询词面提取与 exact_keys 等值匹配。

设计要点（对应 spec/62 §4.2）：
- 从查询中提取匹配词面：完整标识符 run（snake_case/camelCase 整体）、
  带引号词组、点号路径、中文连续片段（完整词面）。
- 与 IndexedDocument.exact_keys 做**大小写归一后的等值匹配**，禁止无边界
  子串匹配（``id`` 不能命中 ``user_id``）。
- key 可带类型前缀（如 ``column:orders.order_amount``），前缀决定
  match_reason；无前缀默认 alias，含点号路径时推断为 table_column。
- 权限：每个授权 filter_group 单独过滤 entries 后匹配，复用 BM25 通道的
  metadata_matches_filters，禁止跨组合并后过滤。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from src.knowledge.bm25_retriever import (
    IndexedDocument,
    candidate_from_document,
    metadata_matches_filters,
)
from src.knowledge.retrieval_contracts import ExactMatchConfig, RetrievalCandidate
from src.logging_config import get_logger

logger = get_logger(__name__)

# 带引号词组：支持半角单双引号与全角弯引号。
_QUOTED_PHRASE = re.compile(r'"([^"]+)"|\'([^\']+)\'|“([^”]+)”|‘([^‘]+)’')
# 点号路径：orders.order_amount / metric.gmv 等多段标识符。
_DOTTED_PATH = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+")
# 完整标识符 run（snake_case / camelCase / 缩写整体）。
_IDENTIFIER_RUN = re.compile(r"[A-Za-z0-9_]+")
# 中文连续片段（与共享 tokenizer 同一侧的 CJK 区间）。
_CJK_RUN = re.compile(r"[一-鿿]+")

# exact_keys 类型前缀 -> match_reason 类型后缀。
_KEY_TYPE_BY_PREFIX: dict[str, str] = {
    "table": "table_name",
    "column": "column_name",
    "table_column": "table_column",
    "metric": "metric_code",
    "enum": "enum",
    "abbrev": "abbreviation",
    "alias": "alias",
}

# 单次查询最多提取的词面数量，防止超长查询导致词面爆炸。
_MAX_EXTRACT_TERMS = 64


# 方法作用：解析 exact_keys 中单个 key 的裸键与匹配类型后缀。
# Args: key - 原始 key（可带 "table:"/"column:" 等类型前缀）。
# Returns: (归一化裸键, 类型后缀)；无前缀默认 alias，含点号时推断 table_column。
def parse_exact_key(key: str) -> tuple[str, str]:
    stripped = key.strip()
    suffix = "alias"
    bare = stripped
    if ":" in stripped:
        prefix, rest = stripped.split(":", 1)
        normalized = prefix.strip().lower()
        if normalized in _KEY_TYPE_BY_PREFIX and rest.strip():
            suffix = _KEY_TYPE_BY_PREFIX[normalized]
            bare = rest.strip()
    if suffix == "alias" and "." in bare:
        left, right = bare.split(".", 1)
        if left and right:
            suffix = "table_column"
    return bare.lower(), suffix


# 方法作用：从查询中提取精确匹配词面（引号词组 0.9，其余 1.0）。
# Args: query - 用户查询文本。
# Returns: (归一化词面, 得分) 列表，按提取顺序去重；上限 64 个。
def extract_query_terms(query: str) -> list[tuple[str, float]]:
    terms: list[tuple[str, float]] = []
    seen: set[str] = set()

    # 方法作用：追加词面（归一化小写、去重、限量）。
    def _add(raw: str, score: float) -> None:
        # 上限检查前置：中文连续窗口是 O(n²) 枚举，达到上限后立即短路，
        # 避免超长查询在事件循环内做无意义的窗口归一化。
        if len(terms) >= _MAX_EXTRACT_TERMS:
            return
        normalized = raw.strip().lower()
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        terms.append((normalized, score))

    # 1) 引号词组：整体作为词面，权重 0.9。
    for match in _QUOTED_PHRASE.finditer(query):
        phrase = next(group for group in match.groups() if group is not None)
        _add(phrase, 0.9)
    # 2) 点号路径：整体 + 各段分别作为词面。
    for match in _DOTTED_PATH.finditer(query):
        path = match.group(0)
        _add(path, 1.0)
        for segment in path.split("."):
            _add(segment, 1.0)
    # 3) 完整标识符 run：snake_case/camelCase/缩写整体等值匹配。
    for match in _IDENTIFIER_RUN.finditer(query):
        _add(match.group(0), 1.0)
    # 4) 中文连续片段：全部连续窗口作为完整词面（等值才算命中）。
    for match in _CJK_RUN.finditer(query):
        run = match.group(0)
        for start in range(len(run)):
            for end in range(start + 1, len(run) + 1):
                _add(run[start:end], 1.0)
    return terms


class ExactRetriever:
    """精确匹配检索器：查询词面与 entries.exact_keys 的授权等值匹配。"""

    def __init__(self, config: ExactMatchConfig) -> None:
        """初始化检索器。

        Args: config - 精确匹配通道参数（top_k）。
        Returns: 无。
        """
        self._config = config

    # 方法作用：在单个授权组内对文档做等值匹配，返回按得分排序的匹配项。
    # Args: terms - 提取的查询词面；docs - 该组过滤后的文档。
    # Returns: (得分, 文档, 匹配原因) 列表，得分降序、同分 doc_id 升序。
    @staticmethod
    def _match_entries(
        terms: list[tuple[str, float]],
        docs: Sequence[IndexedDocument],
    ) -> list[tuple[float, IndexedDocument, list[str]]]:
        matches: dict[str, tuple[float, IndexedDocument, list[str]]] = {}
        for doc in docs:
            best_score = 0.0
            reasons: list[str] = []
            for key in doc.exact_keys:
                bare, suffix = parse_exact_key(key)
                for term, term_score in terms:
                    if term != bare:
                        continue
                    reason = f"exact:{suffix}:{bare}"
                    if reason not in reasons:
                        reasons.append(reason)
                    best_score = max(best_score, term_score)
            if best_score > 0:
                matches[doc.doc_id] = (best_score, doc, reasons)
        return sorted(matches.values(), key=lambda item: (-item[0], item[1].doc_id))

    async def search(
        self,
        query: str,
        entries: Sequence[IndexedDocument],
        filter_groups: list[dict[str, Any]],
        top_k: int = 15,
    ) -> list[RetrievalCandidate]:
        """逐授权过滤组过滤 entries 后做精确等值匹配并去重。

        Args: query - 用户查询；entries - 候选索引文档（携带 exact_keys）；
              filter_groups - 授权过滤组列表；top_k - 返回数量上限。
        Returns: 得分降序（1.0 完整等值 / 0.9 引号词组）、同分 resource_id
                 升序的候选；channel_ranks/channel_scores 写入 exact 通道，
                 match_reasons 形如 ``exact:<类型>:<key>``。
        """
        terms = extract_query_terms(query)
        if not terms or not entries:
            logger.debug("精确匹配跳过", term_count=len(terms), entry_count=len(entries))
            return []
        merged: dict[str, RetrievalCandidate] = {}
        for group_index, filters in enumerate(filter_groups):
            filtered = [
                entry for entry in entries
                if metadata_matches_filters(entry.metadata or {}, filters)
            ]
            for score, doc, reasons in self._match_entries(terms, filtered):
                candidate = candidate_from_document(
                    doc,
                    channel="exact",
                    rank=0,
                    score=score,
                    match_reasons=reasons,
                )
                existing = merged.get(candidate.resource_id)
                if existing is None:
                    merged[candidate.resource_id] = candidate
                    continue
                # 同 resource_id 跨组命中：保留更高分者，并合并匹配原因。
                winner, loser = candidate, existing
                if score <= existing.channel_scores.get("exact", 0.0):
                    winner, loser = existing, candidate
                for reason in loser.match_reasons:
                    if reason not in winner.match_reasons:
                        winner.match_reasons.append(reason)
                merged[candidate.resource_id] = winner
            logger.debug(
                "精确匹配分组完成",
                group_index=group_index,
                entry_count=len(filtered),
            )
        ordered = sorted(
            merged.values(),
            key=lambda item: (-item.channel_scores.get("exact", 0.0), item.resource_id),
        )
        results: list[RetrievalCandidate] = []
        for rank, candidate in enumerate(ordered[: max(1, top_k)], start=1):
            candidate.channel_ranks["exact"] = rank
            results.append(candidate)
        logger.debug("精确匹配完成", groups=len(filter_groups), hits=len(results))
        return results
