"""动态 Few-shot 历史 SQL 检索（spec/62 §7，任务 7）。

从长期记忆 SQL_TEMPLATE 与知识库模板候选中选择 0~N 条高相关历史示例：
- 仅使用当前身份 ACL 内、置信度达标、方言与 Schema 兼容的模板；
- 语义相似度以记忆检索排序为代理（Rank 分），叠加表集合/字段重合、
  AST 结构去重与置信度；
- 注入前对 SQL 字面量做脱敏参数化，防止敏感业务值回流 Prompt。
"""

from __future__ import annotations

import asyncio
import difflib
import re
from typing import Any

from pydantic import BaseModel, Field

from src.knowledge.retrieval_contracts import FewShotConfig, RetrievalCandidate
from src.knowledge.tokenizer import tokenize_set
from src.logging_config import get_logger

logger = get_logger(__name__)

# SQL 字面量脱敏：字符串字面量与长数字统一参数化，保留结构学习价值。
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_LONG_NUMBER = re.compile(r"(?<![\w.])(\d{7,})(?![\w.])")
_SQL_COMMENT = re.compile(r"(--[^\n]*|/\*.*?\*/)", re.DOTALL)
# 兜底表名提取：sqlglot 解析失败时用 FROM/JOIN 词面。
_TABLE_KEYWORD = re.compile(
    r"\b(?:from|join)\s+[\"'`]?([A-Za-z_][A-Za-z0-9_.]*)", re.IGNORECASE
)


class FewShotExample(BaseModel):
    """一条脱敏后的历史 SQL 示例。"""

    question: str
    sql: str
    dialect: str = ""
    template_id: str = ""
    source: str = "memory"
    score: float = 0.0
    table_refs: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    match_reasons: list[str] = Field(default_factory=list)


# 方法作用：对 SQL 文本做脱敏参数化（字符串字面量/长数字/注释）。
# Args: sql - 原始 SQL 文本。
# Returns: 脱敏后的 SQL；空输入原样返回。
def mask_sql_literals(sql: str) -> str:
    if not sql:
        return ""
    masked = _SQL_COMMENT.sub(" ", sql)
    masked = _STRING_LITERAL.sub("'?'", masked)
    masked = _LONG_NUMBER.sub("?", masked)
    return re.sub(r"\s+", " ", masked).strip()


# 方法作用：从 SQL 文本提取引用的表名（sqlglot 优先，失败回退词面正则）。
# Args: sql - SQL 文本；dialect - 方言，用于解析器选择。
# Returns: 小写表名列表（去重保序）。
def extract_table_refs(sql: str, dialect: str = "") -> list[str]:
    tables: list[str] = []
    try:
        import sqlglot

        expression = sqlglot.parse_one(sql, dialect=dialect or None)
        for table in expression.find_all(sqlglot.exp.Table):
            name = str(table.name or "")
            if name:
                tables.append(name.lower())
    except Exception as exc:
        # 降级路径必须留痕：sqlglot 解析失败回退 FROM/JOIN 词面提取。
        logger.debug("SQL 表名解析失败，回退词面提取", error=type(exc).__name__)
        for match in _TABLE_KEYWORD.finditer(sql):
            raw = match.group(1).strip("\"'`")
            tables.append(raw.split(".")[-1].lower())
    return list(dict.fromkeys(tables))


# 方法作用：生成 SQL 的结构签名（AST 归一化文本，失败回退词面骨架）。
# Args: sql - SQL 文本；dialect - 方言。
# Returns: 归一化签名文本。
def sql_structure_signature(sql: str, dialect: str = "") -> str:
    try:
        import sqlglot

        expression = sqlglot.parse_one(sql, dialect=dialect or None)
        return expression.sql(dialect="sqlite", pretty=False).lower()
    except Exception as exc:
        # 降级路径必须留痕：sqlglot 解析失败回退词面骨架签名。
        logger.debug("SQL 结构签名解析失败，回退词面骨架", error=type(exc).__name__)
        tokens = tokenize_set(sql)
        return " ".join(tokens)


# 方法作用：计算两个签名的结构相似度（0~1）。
# Args: left/right - 两个签名文本。
# Returns: difflib 相似度比率。
def _structure_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return difflib.SequenceMatcher(a=left, b=right).ratio()


class FewShotRetriever:
    """动态 Few-shot 检索器：记忆模板 + 知识模板候选统一排序与过滤。"""

    # 方法作用：初始化 Few-shot 检索器。
    # Args: config - Few-shot 配置；memory_store - LongTermMemoryStore（可选）。
    # Returns: 无返回值。
    def __init__(self, config: FewShotConfig, memory_store: Any | None = None) -> None:
        self._config = config
        self._memory_store = memory_store

    # 方法作用：检索并排序历史 SQL 示例（0~max_examples 条，不强制填满）。
    # Args: query - 用户问题；dialect - 当前数据源方言；datasource - 数据源名称；
    #       identity - 请求身份（tenant_id/user_id/role 三元组字典）；
    #       schema_tables - 当前授权 Schema 表名集合（小写），None 表示不校验；
    #       extra_candidates - 混合检索产出的 few_shot 类型候选（知识库模板）。
    # Returns: 脱敏后的 Few-shot 示例列表（已去重、已过滤）。
    async def retrieve(
        self,
        query: str,
        dialect: str = "",
        datasource: str = "",
        identity: dict[str, Any] | None = None,
        schema_tables: set[str] | None = None,
        extra_candidates: list[RetrievalCandidate] | None = None,
    ) -> list[FewShotExample]:
        effective_identity = identity or {}
        memory_examples = await self._load_memory_examples(
            query, effective_identity, dialect, datasource, schema_tables
        )
        knowledge_examples = self._load_knowledge_examples(
            extra_candidates or [], dialect, datasource, schema_tables
        )
        ranked = self._rank_examples(query, memory_examples + knowledge_examples, dialect)
        deduped = self._dedup_by_structure(ranked)
        selected = deduped[: self._config.max_examples]
        logger.debug(
            "动态 Few-shot 检索完成",
            memory_count=len(memory_examples),
            knowledge_count=len(knowledge_examples),
            selected=len(selected),
        )
        return selected

    # 方法作用：从长期记忆加载 SQL 模板并做方言/Schema/置信度过滤与脱敏。
    # Args: query - 用户问题；identity - 请求身份；dialect - 方言；datasource - 数据源；schema_tables - 授权表集合。
    # Returns: 候选示例列表。
    async def _load_memory_examples(
        self,
        query: str,
        identity: dict[str, Any],
        dialect: str,
        datasource: str,
        schema_tables: set[str] | None,
    ) -> list[FewShotExample]:
        if self._memory_store is None:
            return []
        from src.security.tenant_policy import RequestIdentity

        request_identity = RequestIdentity(
            tenant_id=int(identity.get("tenant_id") or 0),
            user_id=int(identity.get("user_id") or 0),
            role=str(identity.get("role") or ""),
            username=str(identity.get("username") or ""),
        )
        try:
            memories = await self._memory_store.search(
                query,
                memory_type=None,
                top_k=max(self._config.max_examples * 6, 12),
                identity=request_identity,
            )
        except Exception as exc:
            logger.warning(
                "Few-shot 记忆检索失败，跳过记忆示例",
                error=type(exc).__name__,
                reason=str(exc)[:120],
            )
            return []
        examples: list[FewShotExample] = []
        for rank, memory in enumerate(memories, start=1):
            payload = memory.payload or {}
            sql_text = str(payload.get("sql") or "")
            if not sql_text:
                continue
            if str(payload.get("dialect") or "").lower() != dialect.lower():
                continue
            if float(memory.confidence) < self._config.min_confidence:
                continue
            example = self._build_example(
                question=str(payload.get("question") or memory.content),
                sql_text=sql_text,
                dialect=dialect,
                template_id=memory.id,
                source="memory",
                semantic_rank=rank,
                confidence=float(memory.confidence),
                schema_tables=schema_tables,
                metadata=dict(memory.payload or {}),
            )
            if example is not None:
                examples.append(example)
        return examples

    # 方法作用：从混合检索候选中提取知识库 SQL 模板示例。
    # Args: candidates - few_shot 类型候选；dialect/datasource - 匹配条件；schema_tables - 授权表集合。
    # Returns: 候选示例列表。
    def _load_knowledge_examples(
        self,
        candidates: list[RetrievalCandidate],
        dialect: str,
        datasource: str,
        schema_tables: set[str] | None,
    ) -> list[FewShotExample]:
        examples: list[FewShotExample] = []
        for rank, candidate in enumerate(
            [item for item in candidates if item.resource_type == "few_shot"], start=1
        ):
            content = candidate.content or ""
            sql_text = self._extract_sql_from_content(content)
            if not sql_text:
                continue
            candidate_dialect = str(candidate.metadata.get("dialect") or dialect)
            if candidate_dialect.lower() != dialect.lower():
                continue
            candidate_datasource = str(candidate.metadata.get("datasource") or datasource)
            if candidate_datasource and datasource and candidate_datasource != datasource:
                continue
            confidence = float(candidate.metadata.get("confidence") or 0.5)
            if confidence < self._config.min_confidence:
                continue
            example = self._build_example(
                question=str(candidate.metadata.get("question") or candidate.title),
                sql_text=sql_text,
                dialect=dialect,
                template_id=candidate.resource_id,
                source="knowledge",
                semantic_rank=rank,
                confidence=confidence,
                schema_tables=schema_tables,
                metadata=dict(candidate.metadata),
            )
            if example is not None:
                examples.append(example)
        return examples

    # 方法作用：从知识正文提取 SQL 段（支持 ```sql 代码块或 SQL: 前缀）。
    # Args: content - 知识正文。
    # Returns: SQL 文本；无有效段时返回空串。
    @staticmethod
    def _extract_sql_from_content(content: str) -> str:
        fence = re.search(r"```(?:sql)?\s*(.+?)```", content, re.DOTALL | re.IGNORECASE)
        if fence:
            return fence.group(1).strip()
        marker = re.search(r"(?:^|\n)\s*SQL\s*[:：]\s*(.+)", content, re.IGNORECASE)
        if marker:
            return marker.group(1).strip()
        return ""

    # 方法作用：构建单条脱敏示例，校验 Schema 表集合兼容性。
    # Args: question/sql_text/dialect/template_id/source/semantic_rank/confidence/schema_tables/metadata - 示例要素。
    # Returns: FewShotExample；不兼容时返回 None。
    def _build_example(
        self,
        question: str,
        sql_text: str,
        dialect: str,
        template_id: str,
        source: str,
        semantic_rank: int,
        confidence: float,
        schema_tables: set[str] | None,
        metadata: dict[str, Any],
    ) -> FewShotExample | None:
        table_refs = extract_table_refs(sql_text, dialect)
        if schema_tables is not None and table_refs:
            unknown = [table for table in table_refs if table not in schema_tables]
            if unknown:
                logger.debug(
                    "Few-shot 示例因 Schema 不兼容被剔除",
                    template_id=template_id[:40],
                    unknown_count=len(unknown),
                )
                return None
        rank_score = 1.0 / (semantic_rank + 1.0)
        return FewShotExample(
            question=question[:300],
            sql=mask_sql_literals(sql_text),
            dialect=dialect,
            template_id=template_id,
            source=source,
            score=round(rank_score, 6),
            table_refs=table_refs,
            confidence=confidence,
            match_reasons=[
                f"semantic_rank:{semantic_rank}",
                *metadata.get("match_reasons", []),
            ],
        )

    # 方法作用：综合语义排名、表集合重合、置信度与方言一致计算最终排序。
    # Args: query - 用户问题；examples - 候选示例；dialect - 当前方言。
    # Returns: 按得分降序的示例列表。
    def _rank_examples(
        self, query: str, examples: list[FewShotExample], dialect: str
    ) -> list[FewShotExample]:
        query_tables = set(tokenize_set(query))
        scored: list[tuple[float, int, FewShotExample]] = []
        for index, example in enumerate(examples):
            table_overlap = 0.0
            if example.table_refs and query_tables:
                matched = sum(
                    1
                    for table in example.table_refs
                    if any(part in query_tables for part in tokenize_set(table))
                )
                table_overlap = matched / len(example.table_refs)
            score = (
                example.score * 0.45
                + table_overlap * 0.25
                + example.confidence * 0.15
                + (0.15 if example.dialect.lower() == dialect.lower() else 0.0)
            )
            scored.append((round(score, 6), index, example))
        scored.sort(key=lambda triple: (-triple[0], triple[1]))
        for score, _, example in scored:
            example.score = score
        return [example for _, _, example in scored]

    # 方法作用：按 AST 结构签名去重，结构高度重复的示例只保留最高分一条。
    # Args: examples - 已排序示例。
    # Returns: 去重后的示例列表。
    def _dedup_by_structure(self, examples: list[FewShotExample]) -> list[FewShotExample]:
        kept: list[FewShotExample] = []
        signatures: list[tuple[FewShotExample, str]] = []
        for example in examples:
            signature = sql_structure_signature(example.sql, example.dialect)
            duplicate = False
            for other, other_signature in signatures:
                if _structure_similarity(signature, other_signature) >= (
                    self._config.dedup_structure_threshold
                ):
                    duplicate = True
                    logger.debug(
                        "Few-shot 结构重复示例被去重",
                        kept_template_id=other.template_id[:40],
                        dropped_template_id=example.template_id[:40],
                    )
                    break
            if not duplicate:
                kept.append(example)
                signatures.append((example, signature))
        return kept


# 方法作用：把 Few-shot 示例转换为 generate_sql grounding 兼容的字典列表。
# Args: examples - 示例列表。
# Returns: [{question, sql, dialect, source, score}] 字典列表。
def examples_to_state(examples: list[FewShotExample]) -> list[dict[str, Any]]:
    return [
        {
            "question": example.question,
            "sql": example.sql,
            "dialect": example.dialect,
            "source": example.source,
            "score": example.score,
            "template_id": example.template_id,
        }
        for example in examples
    ]
