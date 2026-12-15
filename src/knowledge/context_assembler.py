"""Token 感知的分类型上下文组装器（spec/62 §8，任务 8）。

职责边界：
- 检索候选 → 按 P0/P1/P2 优先级与字符预算选择完整条目，预算不足按
  优先级移除完整候选（禁止腰斩 JSON/SQL/字段定义的中间部分）；
- 枚举字典按最终候选表过滤、与 Schema 行内枚举去重、按条目边界截断；
- JOIN 路径必需表输出为 protected_tables，供 Prompt 裁剪保护。
"""

from __future__ import annotations

import json
from typing import Any

from src.knowledge.retrieval_contracts import (
    ContextBudgetConfig,
    ContextDroppedItem,
    ContextSelectionResult,
    RetrievalCandidate,
)
from src.logging_config import get_logger

logger = get_logger(__name__)

# 候选类型 → 注入优先级：P0 当前问题必需（指标/核心规则），P1 高相关辅助，P2 补充知识。
_TYPE_PRIORITY: dict[str, str] = {
    "metric": "P0",
    "few_shot": "P1",
    "knowledge": "P2",
    "table": "P0",
    "column": "P1",
    "enum": "P1",
}
_PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2}


# 方法作用：估算一条候选渲染为 Prompt 片段的字符成本。
# Args: candidate - 检索候选。
# Returns: 估算字符数（含分隔开销）。
def _estimate_candidate_chars(candidate: RetrievalCandidate) -> int:
    content_len = len(candidate.content or "")
    title_len = len(candidate.title or "")
    locator_len = len(json.dumps(candidate.locator, ensure_ascii=False)) if candidate.locator else 0
    return content_len + title_len + locator_len + 24


# 方法作用：按条目边界截断字符串列表，绝不截断条目中间内容。
# Args: items - 完整条目列表；budget_chars - 字符预算。
# Returns: (保留条目, 被移除条数)。
def boundary_truncate_list(items: list[str], budget_chars: int) -> tuple[list[str], int]:
    kept: list[str] = []
    used = 0
    dropped = 0
    for item in items:
        cost = len(item) + 2
        if kept and used + cost > budget_chars:
            dropped += len(items) - len(kept)
            break
        kept.append(item)
        used += cost
    return kept, dropped


# 方法作用：过滤枚举字典——只保留最终候选表相关的枚举，去除 Schema 行内已渲染的列，按预算截断完整值列表。
# Args: enum_dictionary - 原始枚举字典（键为 table.column 或 column）；selected_tables - 最终进 Prompt 的表名集合；
#       schema_rendered_keys - Schema 行内已完整渲染枚举的键集合；budget_chars - 枚举段字符预算。
# Returns: (过滤后的枚举字典, 被裁剪的键列表)。
def filter_enum_dictionary(
    enum_dictionary: dict[str, list[str]],
    selected_tables: set[str],
    schema_rendered_keys: set[str] | None = None,
    budget_chars: int = 2500,
) -> tuple[dict[str, list[str]], list[str]]:
    rendered = schema_rendered_keys or set()
    filtered: dict[str, list[str]] = {}
    dropped_keys: list[str] = []
    used = 0
    lowered_tables = {table.lower() for table in selected_tables}
    for key, values in enum_dictionary.items():
        key_str = str(key)
        table_name = key_str.split(".", 1)[0].lower() if "." in key_str else ""
        if table_name and table_name not in lowered_tables:
            dropped_keys.append(key_str)
            continue
        if key_str in rendered:
            dropped_keys.append(key_str)
            continue
        bound_values, dropped_count = boundary_truncate_list(
            [str(value) for value in values], max(0, budget_chars - used)
        )
        if dropped_count:
            logger.debug(
                "枚举值按预算截断完整条目",
                key=key_str[:40],
                dropped_count=dropped_count,
            )
        if not bound_values:
            dropped_keys.append(key_str)
            continue
        cost = len(key_str) + len(json.dumps(bound_values, ensure_ascii=False)) + 4
        used += cost
        filtered[key_str] = bound_values
    return filtered, dropped_keys


class ContextAssembler:
    """分类型上下文选择与预算对账。"""

    # 方法作用：初始化上下文组装器。
    # Args: config - 上下文预算配置。
    # Returns: 无返回值。
    def __init__(self, config: ContextBudgetConfig) -> None:
        self._config = config

    # 方法作用：从融合重排后的候选中按优先级与预算选择上下文条目。
    # Args: candidates - 融合/重排后的候选（不含 table 类型，表选择由 Schema 管线负责）；
    #       few_shot - 动态 Few-shot 示例列表；grounding_budget - grounding 段字符预算（默认取配置）。
    # Returns: ContextSelectionResult（selected/dropped/estimated_chars/few_shot_examples）。
    def select_context(
        self,
        candidates: list[RetrievalCandidate],
        few_shot: list[dict[str, Any]] | None = None,
        grounding_budget: int | None = None,
    ) -> ContextSelectionResult:
        result = ContextSelectionResult()
        budget = grounding_budget if grounding_budget is not None else self._config.grounding_chars
        few_shot_budget = min(self._config.few_shot_chars, budget)

        # 1) Few-shot：按 item 边界注入，不强制填满。
        used = 0
        seen_sql: set[str] = set()
        for example in few_shot or []:
            sql_key = str(example.get("sql") or "")
            if sql_key and sql_key in seen_sql:
                result.dropped.append(
                    ContextDroppedItem(
                        resource_id=str(example.get("template_id") or "few_shot"),
                        resource_type="few_shot",
                        priority="P1",
                        reason="duplicate_sql",
                    )
                )
                continue
            rendered = (
                f"问题: {example.get('question', '')}\nSQL: {sql_key}"
            )
            cost = len(rendered) + 8
            if used + cost > few_shot_budget:
                result.dropped.append(
                    ContextDroppedItem(
                        resource_id=str(example.get("template_id") or "few_shot"),
                        resource_type="few_shot",
                        priority="P1",
                        reason="budget_exceeded",
                    )
                )
                continue
            seen_sql.add(sql_key)
            result.few_shot_examples.append(example)
            used += cost

        # 2) 知识/指标/枚举候选：按优先级 P0→P1→P2 排序，预算不足移除完整候选。
        remaining = max(0, budget - used)
        ordered = sorted(
            candidates,
            key=lambda item: (
                _PRIORITY_ORDER.get(_TYPE_PRIORITY.get(item.resource_type, "P2"), 2),
                -item.final_score or -item.rrf_score,
                item.resource_id,
            ),
        )
        for item in ordered:
            if item.resource_type == "table":
                # 表候选由 Schema 管线处理，这里只登记保护表。
                if item.join_paths:
                    for path in item.join_paths:
                        result.protected_tables.extend(
                            table for table in path.tables if table not in result.protected_tables
                        )
                continue
            cost = _estimate_candidate_chars(item)
            if cost > remaining:
                result.dropped.append(
                    ContextDroppedItem(
                        resource_id=item.resource_id,
                        resource_type=item.resource_type,
                        priority=_TYPE_PRIORITY.get(item.resource_type, "P2"),
                        reason="budget_exceeded",
                    )
                )
                continue
            remaining -= cost
            result.estimated_chars += cost
            result.selected.append(item)
        result.enum_dictionary, enum_dropped = self._filter_enum_for_candidates(
            result.selected, result.protected_tables
        )
        if enum_dropped:
            logger.debug("上下文组装枚举裁剪完成", dropped_count=len(enum_dropped))
        logger.debug(
            "上下文组装完成",
            selected=len(result.selected),
            dropped=len(result.dropped),
            few_shot=len(result.few_shot_examples),
            estimated_chars=result.estimated_chars,
        )
        return result

    # 方法作用：为选中的候选过滤关联枚举（当前实现委托 filter_enum_dictionary，键关联候选 metadata）。
    # Args: selected - 已选候选；protected_tables - JOIN 保护表集合。
    # Returns: (枚举字典, 裁剪键列表)。
    @staticmethod
    def _filter_enum_for_candidates(
        selected: list[RetrievalCandidate], protected_tables: list[str]
    ) -> tuple[dict[str, list[str]], list[str]]:
        # 枚举注入由 generate_sql 阶段基于最终 prompt 表执行；此处仅返回空实现占位契约。
        return {}, []
