"""知识检索离线评测指标。

既有 API（``RetrievalEvaluationReport`` / ``evaluate_retrieval_cases``）保持
不变；后半部分为 Hybrid RAG 消融评测扩展：NDCG@K、表/列级 Recall@K、
JOIN 路径覆盖率、Few-shot 命中率、延迟分位数与 ``HybridRetrievalReport``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence, Set

from src.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalEvaluationReport:
    """检索质量和安全评测结果。"""

    recall_at_k: float
    mrr_at_k: float
    citation_hit_rate: float
    unauthorized_hits: int
    case_count: int
    answered_case_count: int
    top_k: int

    # 方法作用：将评测报告转换为 JSON 兼容字典。
    # Args: self - 评测报告对象。
    # Returns: 评测指标字典。
    def to_dict(self) -> dict[str, Any]:
        logger.debug("检索评测报告序列化入口", case_count=self.case_count)
        result = self.__dict__.copy()
        logger.info("检索评测报告序列化完成", recall=self.recall_at_k, mrr=self.mrr_at_k)
        return result


# 方法作用：根据标注相关 ID 和实际召回 ID 计算检索质量与越权指标。
# Args: cases - 含 query/relevant_ids/authorized_ids 的标注用例；retrieved - 查询到的 ID 列表映射；top_k - 评测截断位置。
# Returns: RetrievalEvaluationReport。
def evaluate_retrieval_cases(
    cases: list[dict[str, Any]], retrieved: dict[str, list[str]], top_k: int = 5,
) -> RetrievalEvaluationReport:
    logger.debug("检索评测入口", cases=len(cases), top_k=top_k)
    if top_k <= 0:
        raise ValueError("top_k 必须大于零")
    recall_values: list[float] = []
    reciprocal_values: list[float] = []
    citation_hits = 0
    answered = 0
    unauthorized = 0
    for case in cases:
        query = str(case.get("query", ""))
        relevant = {str(value) for value in (case.get("relevant_ids", []) or [])}
        ids = [str(value) for value in (retrieved.get(query, []) or [])[:top_k]]
        authorized_values = case.get("authorized_ids")
        if authorized_values is not None:
            authorized = {str(value) for value in (authorized_values or [])}
            unauthorized += sum(1 for item_id in ids if item_id not in authorized)
        if not relevant:
            continue
        answered += 1
        hits = relevant & set(ids)
        recall_values.append(len(hits) / len(relevant))
        if hits:
            citation_hits += 1
            first_rank = next(index for index, item_id in enumerate(ids, start=1) if item_id in relevant)
            reciprocal_values.append(1 / first_rank)
        else:
            reciprocal_values.append(0.0)
    report = RetrievalEvaluationReport(
        recall_at_k=sum(recall_values) / len(cases) if cases else 0.0,
        mrr_at_k=sum(reciprocal_values) / answered if answered else 0.0,
        citation_hit_rate=citation_hits / answered if answered else 0.0,
        unauthorized_hits=unauthorized,
        case_count=len(cases),
        answered_case_count=answered,
        top_k=top_k,
    )
    logger.info("检索评测完成", recall=report.recall_at_k, mrr=report.mrr_at_k,
                citation_hit_rate=report.citation_hit_rate, unauthorized=unauthorized)
    return report


# ── Hybrid RAG 消融评测扩展指标（不改动上方既有 API） ──


# 方法作用：按 case_id（回退 query 键）从召回映射中取出有序 ID 列表。
# Args: mapping - case_id 或 query 到有序召回 ID 列表的映射；case - 标注用例。
# Returns: 召回 ID 字符串列表（映射缺失时为空列表）。
def _lookup_ranked(mapping: dict[str, list[str]], case: dict[str, Any]) -> list[str]:
    case_id = str(case.get("case_id", ""))
    if case_id in mapping:
        return [str(value) for value in (mapping.get(case_id) or [])]
    query = str(case.get("query", ""))
    return [str(value) for value in (mapping.get(query) or [])]


# 方法作用：计算标准 NDCG@K，折损使用 log2(rank+1)，IDCG 按理想排名截断到 K。
# Args: ranked_ids - 有序召回 ID 列表；relevant - 相关 ID 集合；k - 截断位置。
# Returns: 0 到 1 之间的 NDCG 分数；无相关标注或无命中时为 0.0。
# Raises: ValueError - k 非正。
def ndcg_at_k(ranked_ids: Sequence[str], relevant: Set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k 必须大于零")
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    dcg = 0.0
    for rank, item_id in enumerate(list(ranked_ids)[:k], start=1):
        if item_id in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    result = dcg / idcg if idcg else 0.0
    logger.debug("NDCG 计算完成", dcg=round(dcg, 6), idcg=round(idcg, 6), k=k)
    return result


# 方法作用：计算带相关标注的宏平均 Recall@K（空标注案例不计入分母）。
# Args: cases - 标注用例列表；retrieved_by_case - 召回映射；field - 相关标注字段名；k - 截断位置。
# Returns: 宏平均 Recall@K；无带标注案例时为 0.0。
def _macro_recall_at_k(
    cases: list[dict[str, Any]],
    retrieved_by_case: dict[str, list[str]],
    field: str,
    k: int,
) -> float:
    recall_sum = 0.0
    answered = 0
    for case in cases:
        relevant = {str(value) for value in (case.get(field, []) or [])}
        if not relevant:
            continue
        answered += 1
        ranked = _lookup_ranked(retrieved_by_case, case)
        hits = relevant & set(ranked[:k])
        recall_sum += len(hits) / len(relevant)
    result = recall_sum / answered if answered else 0.0
    logger.debug("宏平均 Recall 完成", field=field, k=k, answered=answered, value=round(result, 6))
    return result


# 方法作用：计算表级宏平均 Recall@K（默认 K=1/3/5/10）。
# Args: cases - 含 relevant_tables 的标注用例；retrieved_tables_by_case - case_id（或 query）到有序表名列表的映射；ks - 截断位置序列。
# Returns: 形如 {"recall@1": x, ...} 的指标字典。
# Raises: ValueError - 任一 k 非正。
def evaluate_table_recall(
    cases: list[dict[str, Any]],
    retrieved_tables_by_case: dict[str, list[str]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    for k in ks:
        if k <= 0:
            raise ValueError("k 必须大于零")
    logger.debug("表级召回评测入口", cases=len(cases), ks=ks)
    result = {f"recall@{k}": _macro_recall_at_k(cases, retrieved_tables_by_case, "relevant_tables", k) for k in ks}
    logger.info("表级召回评测完成", **{key: round(value, 4) for key, value in result.items()})
    return result


# 方法作用：计算列级宏平均 Recall@K（默认 K=5/10），相关列格式为 table.column。
# Args: cases - 含 relevant_columns 的标注用例；retrieved_columns_by_case - case_id（或 query）到有序列标识列表的映射；ks - 截断位置序列。
# Returns: 形如 {"recall@5": x, ...} 的指标字典。
# Raises: ValueError - 任一 k 非正。
def evaluate_column_recall(
    cases: list[dict[str, Any]],
    retrieved_columns_by_case: dict[str, list[str]],
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float]:
    for k in ks:
        if k <= 0:
            raise ValueError("k 必须大于零")
    logger.debug("列级召回评测入口", cases=len(cases), ks=ks)
    result = {f"recall@{k}": _macro_recall_at_k(cases, retrieved_columns_by_case, "relevant_columns", k) for k in ks}
    logger.info("列级召回评测完成", **{key: round(value, 4) for key, value in result.items()})
    return result


# 方法作用：取出单条 JOIN 路径的表集合（兼容 SchemaJoinPath 与 {"tables": [...]} 字典）。
# Args: path - 路径对象或字典。
# Returns: 路径包含的表名集合。
def _path_tables(path: Any) -> set[str]:
    tables: Any = getattr(path, "tables", None)
    if tables is None and isinstance(path, dict):
        tables = path.get("tables")
    return {str(table) for table in (tables or [])}


# 方法作用：计算案例 required_join_tables 中已被某条召回路径覆盖的表集合。
# Args: case - 含 required_join_tables 的标注用例；paths - 该案例召回的路径列表。
# Returns: 已覆盖的必需表名集合。
def _covered_required(case: dict[str, Any], paths: list[Any]) -> set[str]:
    required = [str(value) for value in (case.get("required_join_tables", []) or [])]
    path_table_sets = [_path_tables(path) for path in paths]
    return {table for table in required if any(table in tables for tables in path_table_sets)}


# 方法作用：评测 JOIN 路径覆盖——必需表被路径完整覆盖的案例内比例（宏平均）、
#          案例级完全覆盖率和桥接表（required 中不属于 relevant_tables 的表）命中率。
# Args: cases - 含 required_join_tables/relevant_tables 的标注用例；retrieved_join_paths_by_case - case_id 到路径列表（SchemaJoinPath 或字典）的映射。
# Returns: join_coverage_rate / join_complete_rate / bridge_table_hit_rate / join_case_count 指标字典。
def evaluate_join_path_coverage(
    cases: list[dict[str, Any]],
    retrieved_join_paths_by_case: dict[str, list[Any]],
) -> dict[str, float]:
    coverage_ratios: list[float] = []
    complete_cases = 0
    bridge_ratios: list[float] = []
    for case in cases:
        required = [str(value) for value in (case.get("required_join_tables", []) or [])]
        if not required:
            continue
        paths = retrieved_join_paths_by_case.get(str(case.get("case_id", "")), []) or []
        covered = _covered_required(case, paths)
        coverage_ratios.append(len(covered) / len(required))
        complete_cases += int(len(covered) == len(required))
        relevant_tables = {str(value) for value in (case.get("relevant_tables", []) or [])}
        bridges = [table for table in required if table not in relevant_tables]
        if bridges:
            bridge_ratios.append(sum(1 for table in bridges if table in covered) / len(bridges))
    case_total = len(coverage_ratios)
    result = {
        "join_coverage_rate": sum(coverage_ratios) / case_total if case_total else 0.0,
        "join_complete_rate": complete_cases / case_total if case_total else 0.0,
        "bridge_table_hit_rate": sum(bridge_ratios) / len(bridge_ratios) if bridge_ratios else 0.0,
        "join_case_count": float(case_total),
    }
    logger.info(
        "JOIN 路径覆盖评测完成",
        join_case_count=case_total,
        join_coverage_rate=round(result["join_coverage_rate"], 4),
        bridge_table_hit_rate=round(result["bridge_table_hit_rate"], 4),
    )
    return result


# 方法作用：计算 Few-shot 命中率——带 relevant_template_ids 的案例中，
#          前 K 条召回模板至少命中一条相关模板的案例占比。
# Args: cases - 标注用例；retrieved_template_ids_by_case - case_id（或 query）到有序模板 ID 列表的映射；k - 截断位置。
# Returns: 0 到 1 之间的命中率；无带标注案例时为 0.0。
def evaluate_few_shot_hit_rate(
    cases: list[dict[str, Any]],
    retrieved_template_ids_by_case: dict[str, list[str]],
    k: int = 3,
) -> float:
    if k <= 0:
        raise ValueError("k 必须大于零")
    hits = 0
    answered = 0
    for case in cases:
        relevant = {str(value) for value in (case.get("relevant_template_ids", []) or [])}
        if not relevant:
            continue
        answered += 1
        ranked = _lookup_ranked(retrieved_template_ids_by_case, case)
        if relevant & set(ranked[:k]):
            hits += 1
    result = hits / answered if answered else 0.0
    logger.debug("Few-shot 命中率完成", answered=answered, hits=hits, k=k)
    return result


# 方法作用：计算延迟分位数（p50/p95 采用线性插值）与均值，纯确定性。
# Args: latencies_ms - 毫秒延迟序列。
# Returns: {"p50": x, "p95": y, "mean": z}；空输入返回全 0。
def compute_latency_percentiles(latencies_ms: Sequence[float]) -> dict[str, float]:
    values = sorted(float(value) for value in latencies_ms)
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}

    # 方法作用：线性插值法计算分位数，与 numpy 默认 percentile 语义一致。
    def percentile(ratio: float) -> float:
        if len(values) == 1:
            return values[0]
        position = (len(values) - 1) * ratio
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return values[lower]
        fraction = position - lower
        return values[lower] * (1.0 - fraction) + values[upper] * fraction

    result = {
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "mean": sum(values) / len(values),
    }
    logger.debug("延迟分位数完成", sample_count=len(values), p50=round(result["p50"], 4))
    return result


@dataclass
class HybridRetrievalReport:
    """混合检索单次消融运行的聚合评测报告。

    归因字段：recall_miss（相关表完全未召回）/ rank_error（召回但排在 K 外）/
    join_miss（必需桥接表缺失）/ context_drop（上下文组装阶段丢失，预留）。
    日志红线：仅记录计数与资源 ID，不携带查询正文、知识正文或完整 SQL。
    """

    mode: str
    case_count: int
    evaluated_case_count: int
    table_recall: dict[str, float]
    column_recall: dict[str, float]
    ndcg: float
    ndcg_k: int
    mrr_at_k: float
    knowledge_recall_at_k: float
    few_shot_hit_rate: float
    join_coverage: dict[str, float]
    unauthorized_hits: int
    unauthorized_rate: float
    total_retrieved: int
    embedding_calls: int
    avg_context_chars: float
    latency_ms: dict[str, float]
    recall_miss_count: int
    rank_error_count: int
    join_miss_count: int
    context_drop_count: int
    stale_leak_count: int

    # 方法作用：将评测报告转换为 JSON 兼容字典（嵌套字典做独立拷贝）。
    # Args: self - 评测报告对象。
    # Returns: 全部聚合指标字典。
    def to_dict(self) -> dict[str, Any]:
        logger.debug("混合检索评测报告序列化入口", mode=self.mode, case_count=self.case_count)
        result = dict(self.__dict__)
        result["table_recall"] = dict(self.table_recall)
        result["column_recall"] = dict(self.column_recall)
        result["join_coverage"] = dict(self.join_coverage)
        result["latency_ms"] = dict(self.latency_ms)
        logger.info(
            "混合检索评测报告序列化完成",
            mode=self.mode,
            ndcg=round(self.ndcg, 4),
            unauthorized_rate=round(self.unauthorized_rate, 6),
        )
        return result


# 方法作用：聚合单次消融运行的逐案例结果，计算召回/排名/JOIN/越权/延迟等全部指标。
# Args: mode - 消融模式名；cases - 标注用例列表；results - case_id 到运行结果字典的映射，
#       结果字典需包含 retrieved_tables / retrieved_columns / retrieved_knowledge_ids /
#       retrieved_template_ids（完整有序召回列表，函数内部截断）、join_paths（SchemaJoinPath
#       或 {"tables": [...]} 字典）、unauthorized_count / total_retrieved / latency_ms /
#       embedding_calls / context_chars / context_dropped_count（预留，缺省 0）；
#       k - 主截断位置；table_ks / column_ks - 召回截断序列；stale_ids - 语料中已失效知识 ID 集合。
# Returns: HybridRetrievalReport。
# Raises: ValueError - k 或任一截断位置非正。
def evaluate_hybrid_cases(
    mode: str,
    cases: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    *,
    k: int = 10,
    table_ks: tuple[int, ...] = (1, 3, 5, 10),
    column_ks: tuple[int, ...] = (5, 10),
    stale_ids: set[str] | frozenset[str] | None = None,
) -> HybridRetrievalReport:
    if k <= 0:
        raise ValueError("k 必须大于零")
    logger.debug("混合检索评测聚合入口", mode=mode, cases=len(cases), k=k)
    tables_by_case: dict[str, list[str]] = {}
    columns_by_case: dict[str, list[str]] = {}
    knowledge_by_case: dict[str, list[str]] = {}
    templates_by_case: dict[str, list[str]] = {}
    join_paths_by_case: dict[str, list[Any]] = {}
    ndcg_sum = 0.0
    mrr_sum = 0.0
    knowledge_recall_sum = 0.0
    knowledge_answered = 0
    unauthorized_total = 0
    retrieved_total = 0
    embedding_calls_total = 0
    context_chars_sum = 0.0
    context_drop_total = 0
    stale_leak_total = 0
    latencies: list[float] = []
    recall_miss_count = 0
    rank_error_count = 0
    join_miss_count = 0
    evaluated = 0
    stale_set = set(stale_ids or set())
    for case in cases:
        case_id = str(case.get("case_id", ""))
        run_result = results.get(case_id) or {}
        tables_full = [str(value) for value in (run_result.get("retrieved_tables") or [])]
        columns_full = [str(value) for value in (run_result.get("retrieved_columns") or [])]
        knowledge_full = [str(value) for value in (run_result.get("retrieved_knowledge_ids") or [])]
        templates_full = [str(value) for value in (run_result.get("retrieved_template_ids") or [])]
        paths = list(run_result.get("join_paths") or [])
        tables_by_case[case_id] = tables_full
        columns_by_case[case_id] = columns_full
        knowledge_by_case[case_id] = knowledge_full
        templates_by_case[case_id] = templates_full
        join_paths_by_case[case_id] = paths

        relevant_tables = {str(value) for value in (case.get("relevant_tables", []) or [])}
        if relevant_tables:
            evaluated += 1
            tables_k = tables_full[:k]
            ndcg_sum += ndcg_at_k(tables_k, relevant_tables, k)
            hits_k = relevant_tables & set(tables_k)
            if hits_k:
                first_rank = min(
                    index for index, item_id in enumerate(tables_k, start=1) if item_id in relevant_tables
                )
                mrr_sum += 1.0 / first_rank
            # 归因优先级：完全未召回 > 召回但排在 K 外（逐案例单归因，避免重复计数）。
            if not (relevant_tables & set(tables_full)):
                recall_miss_count += 1
            elif not (relevant_tables <= set(tables_k)):
                rank_error_count += 1

        relevant_knowledge = {str(value) for value in (case.get("relevant_knowledge_ids", []) or [])}
        if relevant_knowledge:
            knowledge_answered += 1
            knowledge_hits = relevant_knowledge & set(knowledge_full[:k])
            knowledge_recall_sum += len(knowledge_hits) / len(relevant_knowledge)

        if case.get("required_join_tables"):
            covered = _covered_required(case, paths)
            required_total = len(case["required_join_tables"])
            if len(covered) < required_total:
                join_miss_count += 1

        unauthorized_total += int(run_result.get("unauthorized_count", 0) or 0)
        retrieved_total += int(run_result.get("total_retrieved", 0) or 0)
        embedding_calls_total += int(run_result.get("embedding_calls", 0) or 0)
        context_chars_sum += float(run_result.get("context_chars", 0) or 0)
        context_drop_total += int(run_result.get("context_dropped_count", 0) or 0)
        latencies.append(float(run_result.get("latency_ms", 0.0) or 0.0))
        if stale_set:
            stale_leak_total += sum(1 for item_id in knowledge_full if item_id in stale_set)

    report = HybridRetrievalReport(
        mode=mode,
        case_count=len(cases),
        evaluated_case_count=evaluated,
        table_recall=evaluate_table_recall(cases, tables_by_case, ks=table_ks),
        column_recall=evaluate_column_recall(cases, columns_by_case, ks=column_ks),
        ndcg=ndcg_sum / evaluated if evaluated else 0.0,
        ndcg_k=k,
        mrr_at_k=mrr_sum / evaluated if evaluated else 0.0,
        knowledge_recall_at_k=knowledge_recall_sum / knowledge_answered if knowledge_answered else 0.0,
        few_shot_hit_rate=evaluate_few_shot_hit_rate(cases, templates_by_case, k=k),
        join_coverage=evaluate_join_path_coverage(cases, join_paths_by_case),
        unauthorized_hits=unauthorized_total,
        unauthorized_rate=unauthorized_total / retrieved_total if retrieved_total else 0.0,
        total_retrieved=retrieved_total,
        embedding_calls=embedding_calls_total,
        avg_context_chars=context_chars_sum / len(cases) if cases else 0.0,
        latency_ms=compute_latency_percentiles(latencies),
        recall_miss_count=recall_miss_count,
        rank_error_count=rank_error_count,
        join_miss_count=join_miss_count,
        context_drop_count=context_drop_total,
        stale_leak_count=stale_leak_total,
    )
    logger.info(
        "混合检索评测聚合完成",
        mode=mode,
        case_count=report.case_count,
        ndcg=round(report.ndcg, 4),
        recall_miss=recall_miss_count,
        rank_error=rank_error_count,
    )
    return report
