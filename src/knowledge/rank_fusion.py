"""RRF 排名融合与异构类型配额归并。

设计要点（对应 spec/62 §4.4）：
- RRF(d) = Σ_i w_i / (k + rank_i(d))，rank 从 1 开始，候选在通道 i 未出现
  则贡献 0；未在 weights 声明的通道默认权重 1.0。
- 去重键为 resource_id（禁止正文哈希）；合并时保留信息最全的候选作为
  基底，并合并各通道排名/得分/匹配原因与 metadata 并集。
- 排序确定：rrf_score 降序、同分 resource_id 升序。
- apply_type_quota 按资源类型分组限额并按类型首次出现轮转归并，防止
  Schema 条目挤掉业务知识。
- 日志红线：只记录计数，不记录查询正文或候选正文。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.knowledge.retrieval_contracts import RetrievalCandidate, RrfFusionConfig
from src.logging_config import get_logger

logger = get_logger(__name__)


# 方法作用：按 RRF 公式融合多通道排名列表并去重排序。
# Args: ranked_lists - 通道名到该通道候选列表（按排名排序）的映射；
#       config - RRF 参数（k、weights、top_k）。
# Returns: rrf_score 降序、同分 resource_id 升序的融合候选（截断到 top_k）。
def rrf_fuse(
    ranked_lists: Mapping[str, Sequence[RetrievalCandidate]],
    config: RrfFusionConfig,
) -> list[RetrievalCandidate]:
    # resource_id -> 累积状态：各通道排名/得分/原因/候选与 RRF 累计分。
    states: dict[str, dict[str, Any]] = {}
    for channel, candidates in ranked_lists.items():
        weight = float(config.weights.get(channel, 1.0))
        for position, candidate in enumerate(candidates, start=1):
            state = states.get(candidate.resource_id)
            if state is None:
                state = {
                    "rrf": 0.0,
                    "ranks": {},
                    "scores": {},
                    "reasons": [],
                    "candidates": [],
                }
                states[candidate.resource_id] = state
            # 未召回通道贡献 0：仅在候选出现的通道累加。
            state["rrf"] += weight / (config.k + position)
            state["ranks"][channel] = position
            if channel in candidate.channel_scores:
                state["scores"][channel] = float(candidate.channel_scores[channel])
            for reason in candidate.match_reasons:
                if reason not in state["reasons"]:
                    state["reasons"].append(reason)
            state["candidates"].append(candidate)
    fused: list[tuple[float, str, RetrievalCandidate]] = []
    for resource_id, state in states.items():
        candidates = state["candidates"]
        # 信息最全 = 携带通道数最多，其次匹配原因最多；并列时取先出现者。
        base_index = max(
            range(len(candidates)),
            key=lambda index: (
                len(candidates[index].channel_ranks),
                len(candidates[index].match_reasons),
                -index,
            ),
        )
        base = candidates[base_index].model_copy(deep=True)
        base.channel_ranks = dict(state["ranks"])
        base.channel_scores = dict(state["scores"])
        base.match_reasons = list(state["reasons"])
        # metadata 并集：基底优先，其余候选仅补齐基底缺失的键。
        metadata = dict(base.metadata)
        for index, candidate in enumerate(candidates):
            if index == base_index:
                continue
            for key, value in candidate.metadata.items():
                metadata.setdefault(key, value)
        base.metadata = metadata
        base.rrf_score = state["rrf"]
        fused.append((state["rrf"], resource_id, base))
    fused.sort(key=lambda item: (-item[0], item[1]))
    results = [candidate for _, _, candidate in fused[: max(1, config.top_k)]]
    logger.debug(
        "RRF 融合完成",
        channels=len(ranked_lists),
        fused_count=len(results),
    )
    return results


# 方法作用：按资源类型配额对融合候选做多样性归并。
# Args: candidates - 融合后的候选（按 rrf_score 排序输入，内部会再排序兜底）；
#       quota - 类型到占比的映射；top_k - 总名额上限。
# Returns: 总数 ≤ top_k 的归并结果；quota 覆盖的类型最多占
#          max(1, round(top_k × 占比)) 条（有候选时至少 1 条），未覆盖类型
#          按剩余名额竞争；类型内部保持 rrf_score 降序，类型间按类型首次
#          出现顺序轮转归并。
def apply_type_quota(
    candidates: Sequence[RetrievalCandidate],
    quota: Mapping[str, float],
    top_k: int,
    *,
    preserve_order: bool = False,
) -> list[RetrievalCandidate]:
    if top_k <= 0 or not candidates:
        return []
    # 排序兜底：rrf_score 降序、同分 resource_id 升序，保证确定性；
    # preserve_order=True 时信任调用方传入顺序（如重排后的 rerank_score 序）。
    if preserve_order:
        ordered = list(candidates)
    else:
        ordered = sorted(candidates, key=lambda item: (-item.rrf_score, item.resource_id))
    buckets: dict[str, list[RetrievalCandidate]] = {}
    bucket_order: list[str] = []
    for candidate in ordered:
        resource_type = candidate.resource_type
        if resource_type not in buckets:
            buckets[resource_type] = []
            bucket_order.append(resource_type)
        buckets[resource_type].append(candidate)
    # 配额上限：quota 覆盖类型 max(1, round(top_k × 占比))；未覆盖类型不截断。
    truncated: dict[str, list[RetrievalCandidate]] = {}
    for resource_type in bucket_order:
        if resource_type in quota:
            limit = max(1, round(top_k * float(quota[resource_type])))
        else:
            limit = len(buckets[resource_type])
        truncated[resource_type] = buckets[resource_type][:limit]
    # 类型首次出现顺序轮转归并，保证多样性与总数上限。
    result: list[RetrievalCandidate] = []
    cursor = 0
    while len(result) < top_k:
        progressed = False
        for resource_type in bucket_order:
            queue = truncated[resource_type]
            if cursor < len(queue):
                result.append(queue[cursor])
                progressed = True
                if len(result) >= top_k:
                    break
        if not progressed:
            break
        cursor += 1
    logger.debug(
        "类型配额归并完成",
        input_count=len(candidates),
        output_count=len(result),
        type_count=len(bucket_order),
    )
    return result
