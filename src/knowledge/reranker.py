"""知识证据轻量确定性重排器与统一重排接口（spec/62 §6）。

LightweightReranker 保持既有行为（6.8.9 兼容与降级路径）；新增统一
``Reranker`` 协议与 ``CrossEncoderReranker`` 可选实现，模型不可用时
自动降级 Lightweight 并在 trace 中记录实际生效方式。
"""

from __future__ import annotations

import asyncio
import math
import re
from typing import Any, Protocol, runtime_checkable

from src.knowledge.asset_models import Evidence
from src.knowledge.retrieval_contracts import (
    RetrievalCandidate,
    RerankerConfig,
)
from src.knowledge.tokenizer import tokenize_set
from src.logging_config import get_logger

logger = get_logger(__name__)


# 方法作用：融合向量、关键词、短语和来源多样性分数，对候选证据做确定性重排。
# Args: evidence - 初始召回证据；query - 用户查询；top_k - 返回数量。
# Returns: 按 rerank 分数降序排列的 Evidence 列表。
def rerank_evidence(evidence: list[Evidence], query: str, top_k: int = 5) -> list[Evidence]:
    logger.debug("知识证据重排入口", candidates=len(evidence), query_chars=len(query), top_k=top_k)
    if top_k <= 0:
        raise ValueError("top_k 必须大于零")
    query_lower = query.lower().strip()
    query_tokens = set(_tokenize(query_lower))
    scored: list[tuple[float, Evidence]] = []
    for item in evidence:
        vector_score = float(item.scores.get("vector", item.scores.get("relevance", 0.0)) or 0.0)
        lexical_score = float(item.scores.get("lexical", 0.0) or 0.0)
        content_lower = item.content.lower()
        field_text = " ".join(
            str(item.metadata.get(key, ""))
            for key in ("table_name", "column_name", "source_file", "tags")
        ).lower()
        phrase_score = 1.0 if query_lower and query_lower in content_lower else 0.0
        if not phrase_score and query_tokens:
            field_tokens = set(_tokenize(field_text))
            phrase_score = 1.0 if query_tokens and query_tokens <= field_tokens else 0.0
        knowledge_priority = float(item.scores.get("knowledge_priority", 0.0) or 0.0)
        score = (
            vector_score * 0.5
            + lexical_score * 0.35
            + phrase_score * 0.15
            + knowledge_priority * 0.4
        )
        scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected: list[Evidence] = []
    source_counts: dict[str, int] = {}
    for base_score, item in scored:
        source = str(item.metadata.get("source_file", "") or item.source_id)
        duplicate_penalty = min(0.15, source_counts.get(source, 0) * 0.08)
        final_score = max(0.0, base_score - duplicate_penalty)
        item.scores["rerank"] = final_score
        item.metadata["rerank_method"] = "vector_lexical_phrase_diversity_v1"
        selected.append(item)
        source_counts[source] = source_counts.get(source, 0) + 1
        if len(selected) >= top_k:
            break
    selected.sort(key=lambda item: item.scores.get("rerank", 0.0), reverse=True)
    # 每次检索都触发，属于循环内进度，按项目规则只能用 debug
    logger.debug("知识证据重排完成", selected=len(selected), sources=len(source_counts))
    return selected


# 方法作用：切分中英文专有名词和字段标识符。
# Args: text - 待分词文本。
# Returns: token 列表。
def _tokenize(text: str) -> list[str]:
    logger.debug("重排器分词入口", text_size=len(text))
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())
    logger.debug("重排器分词完成", token_count=len(tokens))
    return tokens


# ─────────────────────────── 统一重排接口（spec/62 §6） ───────────────────────────


@runtime_checkable
class Reranker(Protocol):
    """统一重排协议：对融合后的候选做最终排序。"""

    # 重排器标识，写入 RetrievalTrace.rerank_method 供评测归因。
    name: str

    # 方法作用：对融合候选重排，返回按最终得分排序的前 top_n 条。
    # Args: query - 用户查询；candidates - RRF 融合后的候选；top_n - 返回数量。
    # Returns: 重排后的候选列表（原对象复用，分数写入 rerank_score/final_score）。
    async def rank(
        self, query: str, candidates: list[RetrievalCandidate], top_n: int
    ) -> list[RetrievalCandidate]: ...


# 方法作用：从候选 metadata 计算业务知识优先级（与 retrieval._knowledge_priority 同表，供候选重排使用）。
# Args: metadata - 候选元数据。
# Returns: 0 到 1 之间的业务优先级。
def knowledge_priority_from_metadata(metadata: dict[str, Any]) -> float:
    category_scores = {
        "business_rule": 1.0,
        "metric": 0.98,
        "indicator": 0.98,
        "sql_template": 0.86,
        "general": 0.78,
        "table": 0.28,
        "column": 0.14,
        "enum_value": 0.12,
    }
    source_scores = {
        "manual_doc": 1.0,
        "user_upload": 0.96,
        "user_correction": 0.95,
        "orm_model": 0.72,
        "db_comment": 0.66,
        "auto_introspect": 0.18,
        "system_warning": 0.0,
    }
    category = str(metadata.get("category", "") or "").strip().lower()
    source = str(metadata.get("source", "") or "").strip().lower()
    category_score = category_scores.get(category, 0.55)
    source_score = source_scores.get(source, 0.5)
    return round(category_score * 0.65 + source_score * 0.35, 4)


# 方法作用：计算查询与候选标题/标识符的精确命中特征（完整标识符等值优先，子词重叠次之）。
# Args: query - 用户查询；candidate - 融合候选。
# Returns: 0 到 1 之间的精确命中分。
def _identifier_hit_score(query: str, candidate: RetrievalCandidate) -> float:
    query_tokens = set(tokenize_set(query))
    if not query_tokens:
        return 0.0
    title_tokens = set(tokenize_set(candidate.title))
    if not title_tokens:
        return 0.0
    full_runs = {
        token
        for token in re.findall(r"[A-Za-z0-9_]+", query.lower())
        if "_" in token or token.isalpha()
    }
    title_lower = candidate.title.lower()
    exact_hits = sum(1 for run in full_runs if run == title_lower)
    if exact_hits:
        return 1.0
    if any(reason.startswith("exact:") for reason in candidate.match_reasons):
        return 1.0
    overlap = len(query_tokens & title_tokens) / len(query_tokens)
    return min(1.0, overlap)


class LightweightCandidateReranker:
    """确定性规则重排：RRF 分为主特征，精确命中/业务优先级/路径完整性为辅。

    兼容 6.8.9 LightweightReranker 的设计语义（确定性、同源去重、多样性），
    但作用于 RetrievalCandidate，且以 RRF 融合分为基准特征，避免规则
    特征完全覆盖多通道融合排序。
    """

    name = "lightweight_rules_v2"

    # 方法作用：对融合候选执行确定性重排。
    # Args: query - 用户查询；candidates - 融合候选；top_n - 返回数量。
    # Returns: 重排后的候选列表。
    async def rank(
        self, query: str, candidates: list[RetrievalCandidate], top_n: int
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []
        max_rrf = max((item.rrf_score for item in candidates), default=0.0) or 1.0
        scored: list[tuple[float, RetrievalCandidate]] = []
        for item in candidates:
            rrf_norm = item.rrf_score / max_rrf
            exact_bonus = _identifier_hit_score(query, item)
            priority = knowledge_priority_from_metadata(item.metadata)
            path_bonus = 1.0 if item.join_paths else 0.0
            base = (
                rrf_norm * 0.55
                + exact_bonus * 0.15
                + priority * 0.15
                + path_bonus * 0.10
                + item.rrf_score * 0.05
            )
            scored.append((base, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1].resource_id))
        selected: list[RetrievalCandidate] = []
        source_counts: dict[str, int] = {}
        for base_score, item in scored:
            source = str(item.metadata.get("source_file", "") or item.resource_id)
            duplicate_penalty = min(0.15, source_counts.get(source, 0) * 0.08)
            final_score = max(0.0, base_score - duplicate_penalty)
            item.rerank_score = round(final_score, 6)
            item.final_score = item.rerank_score
            item.metadata.setdefault("rerank_method", self.name)
            selected.append(item)
            source_counts[source] = source_counts.get(source, 0) + 1
            if len(selected) >= top_n:
                break
        selected.sort(key=lambda item: (-item.rerank_score, item.resource_id))
        return selected


class CrossEncoderReranker:
    """Cross-Encoder 语义重排（sentence-transformers 懒加载，可选依赖）。

    约束：默认不自动下载模型；不在事件循环中做同步推理（to_thread +
    信号量串行）；超时/加载失败/依赖缺失时降级 LightweightCandidateReranker，
    并把实际生效方式写回候选 metadata.rerank_method。
    """

    name = "cross_encoder"

    # 方法作用：初始化 Cross-Encoder 重排器。
    # Args: config - 重排配置（模型路径/超时/批量）。
    # Returns: 无返回值。
    def __init__(self, config: RerankerConfig) -> None:
        self._config = config
        self._fallback = LightweightCandidateReranker()
        self._model: Any = None
        self._load_failed = False
        self._load_lock = asyncio.Lock()
        self._infer_semaphore = asyncio.Semaphore(1)

    # 方法作用：懒加载本地 Cross-Encoder 模型（仅一次，失败后本进程不再重试）。
    # Args: self - 重排器实例。
    # Returns: 模型对象；不可用时返回 None。
    async def _ensure_model(self) -> Any:
        if self._model is not None or self._load_failed:
            return self._model
        async with self._load_lock:
            if self._model is not None or self._load_failed:
                return self._model
            if not self._config.model_path:
                self._load_failed = True
                logger.info("CrossEncoder 未配置模型路径，降级规则重排")
                return None
            try:
                loop = asyncio.get_running_loop()
                self._model = await loop.run_in_executor(
                    None, self._load_model_sync, self._config.model_path
                )
            except Exception as exc:
                self._load_failed = True
                logger.warning(
                    "CrossEncoder 模型加载失败，降级规则重排",
                    error=type(exc).__name__,
                    reason=str(exc)[:120],
                )
                return None
        return self._model

    # 方法作用：同步加载 Cross-Encoder 模型（仅在线程池中执行）。
    # Args: model_path - 本地模型目录。
    # Returns: CrossEncoder 实例。
    @staticmethod
    def _load_model_sync(model_path: str) -> Any:
        from sentence_transformers import CrossEncoder  # 可选依赖，缺失时由调用方降级

        return CrossEncoder(model_path, max_length=512, automodel_args={"local_files_only": True})

    # 方法作用：批量同步推理（仅在线程池中执行，受信号量串行保护）。
    # Args: model - 已加载模型；query - 用户查询；texts - 候选文本列表。
    # Returns: 每个候选的相关性原始分数列表。
    def _predict_sync(self, model: Any, query: str, texts: list[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        scores = model.predict(pairs, batch_size=self._config.batch_size)
        return [float(score) for score in scores]

    # 方法作用：对候选执行 Cross-Encoder 重排，任何失败降级规则重排。
    # Args: query - 用户查询；candidates - 融合候选；top_n - 返回数量。
    # Returns: 重排后的候选列表。
    async def rank(
        self, query: str, candidates: list[RetrievalCandidate], top_n: int
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []
        top_candidates = candidates[: self._config.top_n]
        model = await self._ensure_model()
        if model is None:
            fallback = await self._fallback.rank(query, top_candidates, top_n)
            for item in fallback:
                item.metadata["rerank_method"] = "cross_encoder_fallback_lightweight"
            return fallback
        texts = [self._candidate_text(item) for item in top_candidates]
        try:
            loop = asyncio.get_running_loop()
            async with self._infer_semaphore:
                raw_scores = await asyncio.wait_for(
                    loop.run_in_executor(None, self._predict_sync, model, query, texts),
                    timeout=self._config.timeout_seconds,
                )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            logger.warning(
                "CrossEncoder 推理超时，降级规则重排",
                timeout_seconds=self._config.timeout_seconds,
                error=type(exc).__name__,
            )
            fallback = await self._fallback.rank(query, top_candidates, top_n)
            for item in fallback:
                item.metadata["rerank_method"] = "cross_encoder_timeout_fallback_lightweight"
            return fallback
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "CrossEncoder 推理失败，降级规则重排",
                error=type(exc).__name__,
                reason=str(exc)[:120],
            )
            fallback = await self._fallback.rank(query, top_candidates, top_n)
            for item in fallback:
                item.metadata["rerank_method"] = "cross_encoder_error_fallback_lightweight"
            return fallback
        scored = list(zip(top_candidates, raw_scores, strict=True))
        max_rrf = max((item.rrf_score for item in top_candidates), default=0.0) or 1.0
        for item, raw in scored:
            ce_norm = 1.0 / (1.0 + math.exp(-raw))
            item.rerank_score = round(0.65 * ce_norm + 0.35 * (item.rrf_score / max_rrf), 6)
            item.final_score = item.rerank_score
            item.metadata["rerank_method"] = self.name
        scored.sort(key=lambda pair: (-pair[0].rerank_score, pair[0].resource_id))
        return [item for item, _ in scored[:top_n]]

    # 方法作用：拼接候选重排文本（标题 + 受限正文，截断避免超长输入）。
    # Args: candidate - 融合候选。
    # Returns: 用于相关性推理的文本。
    @staticmethod
    def _candidate_text(candidate: RetrievalCandidate) -> str:
        title = candidate.title or candidate.resource_id
        content = (candidate.content or "")[:600]
        return f"{title}\n{content}".strip()


# 方法作用：按配置构建统一重排器（轻量或 Cross-Encoder）。
# Args: config - 重排配置。
# Returns: Reranker 实例。
def create_reranker(config: RerankerConfig | None = None) -> Reranker:
    effective = config or RerankerConfig()
    if effective.type == "cross_encoder":
        return CrossEncoderReranker(effective)
    return LightweightCandidateReranker()
