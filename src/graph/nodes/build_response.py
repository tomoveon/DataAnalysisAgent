"""4.10 build_response Node — 组装最终响应。"""

from __future__ import annotations

import time

from src.graph.artifacts import build_analysis_artifact
from src.graph.context import read_contexts
from src.graph.outcome import (
    build_decision_summary,
    is_successful_response,
    public_error_message,
    public_failure_reason,
    public_prompt_message,
    sanitize_public_output,
    status_from_response,
)
from src.graph.state import AnalysisState
from src.logging_config import get_logger
from src.security.data_masker import MaskingMetadata

logger = get_logger(__name__)


# 方法作用：限制公开知识文本长度并标记截断。
# Args: value - 待输出值；max_chars - 最大字符数。
# Returns: 未超限原文本或带省略号的截断文本。
def _bounded_text(value: object, max_chars: int = 500) -> str:
    """限制可返回给客户端和历史存储的知识文本，避免原文泄漏和响应膨胀。"""
    text = str(value or "")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


# 收集单源或多源执行完成后的最终 SQL 列表。
# Args: state - LangGraph 当前分析状态。
# Returns: 包含 datasource、dialect、sql 的 SQL 展示条目。
def _build_sql_statements(state: AnalysisState) -> list[dict]:
    """多源优先读取 worker 最终 SQL，单源读取 execute_sql 写回 SQL。"""
    contexts = read_contexts(state)
    logger.debug(
        "最终 SQL 列表构建入口",
        multi_source_count=len(state.get("multi_source_results", []) or []),
    )
    try:
        statements = [
            {
                "datasource": str(result.get("datasource", "")),
                "dialect": str(result.get("dialect", "")),
                "sql": str(result.get("sql", "") or "").strip(),
            }
            for result in (state.get("multi_source_results", []) or [])
            if result.get("success") and str(result.get("sql", "") or "").strip()
        ]
        if not statements:
            sql = str(state.get("generated_sql", "") or "").strip()
            if sql:
                statements = [{
                    "datasource": contexts.routing.datasource,
                    "dialect": contexts.execution.dialect,
                    "sql": sql,
                    "purpose": "primary",
                    "question": contexts.request.user_query,
                }]
        for item in (state.get("supplemental_evidence", []) or []):
            if not (
                isinstance(item, dict)
                and item.get("success")
                and str(item.get("sql", "") or "").strip()
            ):
                continue
            statement = {
                "datasource": contexts.routing.datasource,
                "dialect": str(item.get("dialect", "") or contexts.execution.dialect),
                "sql": str(item.get("sql", "") or "").strip(),
                "purpose": "supplemental",
                "question": str(item.get("question", "") or ""),
            }
            source_questions = list(item.get("source_questions", []) or [])
            if source_questions:
                statement["source_questions"] = source_questions
            statements.append(statement)
        logger.info("最终 SQL 列表构建完成", statement_count=len(statements))
        return statements
    except Exception as exc:
        logger.error("最终 SQL 列表构建失败", error=str(exc), exc_info=True)
        return []


# 将 SQL 列表转换为兼容旧客户端的顶层 SQL 文本。
# Args: statements - 最终 SQL 展示条目。
# Returns: 单源原始 SQL或带数据源注释的多源 SQL 合集。
def _format_sql_statements(statements: list[dict]) -> str:
    """保留单源展示格式，多源使用注释分隔不同数据库语句。"""
    logger.debug("最终 SQL 文本格式化入口", statement_count=len(statements))
    try:
        if not statements:
            logger.info("最终 SQL 文本格式化完成", chars=0)
            return ""
        if len(statements) == 1:
            result = str(statements[0].get("sql", "") or "")
        else:
            result = "\n\n".join(
                f"-- datasource: {item.get('datasource', '')} ({item.get('dialect', '')})\n"
                f"{item.get('sql', '')}"
                for item in statements
            )
        logger.info("最终 SQL 文本格式化完成", chars=len(result))
        return result
    except Exception as exc:
        logger.error("最终 SQL 文本格式化失败", error=str(exc), exc_info=True)
        return ""


# 方法作用：组装统一最终响应，解析展示语言并保存本轮对话历史。
# Args: state - LangGraph 当前分析状态。
# Returns: 含最终响应、对话历史和新增消息的状态增量。
async def build_response_node(state: AnalysisState) -> dict:
    """组装统一最终响应并保存本轮对话历史。

    Args:
        state: LangGraph 当前分析状态。

    Returns:
        包含最终响应、对话历史和新增消息的状态增量。
    """
    _start = time.monotonic()
    contexts = read_contexts(state)
    logger.debug(
        "构建响应入口",
        node="build_response",
        truncated=bool(state.get("query_result_truncated", False)),
    )
    # 展示语言必须早于本节点的默认补参与已知错误装配解析：解析晚于文案生成时，
    # 英文请求会先落到中文硬编码提示，最后只更新 display_language 字段。
    from src.tools.chart_presentation import resolve_language

    display_language = resolve_language(
        contexts.request.user_query,
        state.get("conversation_history", []),
        state.get("display_language", "zh-CN"),
    )

    sql_statements = _build_sql_statements(state)
    sql = _format_sql_statements(sql_statements)
    logger.info(
        "构建响应状态到达",
        has_generated_sql=bool(sql),
        needs_time_range=bool(state.get("needs_time_range", False)),
        multi_source_count=len(state.get("multi_source_results", []) or []),
        data_rows=len(state.get("query_result_sample", []) or []),
        has_analysis=bool(state.get("analysis_result")),
        has_execution_error=bool(state.get("execution_error")),
        execution_error_type=contexts.execution.execution_error_type,
        validation_error_count=len(state.get("validation_errors", []) or []),
    )
    is_time_prompt = (
        bool(state.get("needs_time_range", False))
        and not state.get("multi_source_results")
        and sql == ""
        and not state.get("execution_error")
        and not state.get("validation_errors")
    )
    is_generic_prompt = (
        bool(state.get("needs_input", False))
        and not state.get("needs_time_range", False)
        and not state.get("multi_source_results")
        and sql == ""
        and not state.get("execution_error")
        and not state.get("validation_errors")
    )
    multi_source_results = state.get("multi_source_results", []) or []
    successful_sources = [item for item in multi_source_results if item.get("success")]

    existing_response = state.get("final_response", {}) or {}
    is_direct_response = (
        existing_response.get("source") in {
            "llm_direct", "mcp_agent", "file_analysis", "market_research",
            "forecast", "report", "external_action", "indicator_catalog",
        }
        and existing_response.get("user_query", "") == contexts.request.user_query
    )

    if is_direct_response:
        final_result = dict(existing_response)
        direct_status = str(final_result.get("status", "") or "")
        if final_result.get("success") is False and direct_status != "needs_confirmation":
            final_result.setdefault(
                "error_code",
                "MCP_AGENT_FAILED" if final_result.get("source") == "mcp_agent" else "TASK_FAILED",
            )
            final_result["error_message"] = public_error_message(
                str(final_result["error_code"]),
                fallback=str(final_result.get("error_message") or "任务执行失败"),
                language=display_language,
            )
            final_result["status"] = "failed"
        elif direct_status == "needs_confirmation":
            final_result["status"] = "needs_confirmation"
        else:
            final_result.setdefault("status", "success")
        direct_analysis = final_result.get("analysis", {}) or {}
        direct_groups = (
            direct_analysis.get("indicator_groups", []) or []
            if isinstance(direct_analysis, dict)
            else []
        )
        logger.info(
            "保留直接响应",
            source=final_result.get("source", ""),
            analysis_keys=sorted(direct_analysis) if isinstance(direct_analysis, dict) else [],
            indicator_group_count=len(direct_groups),
        )
    elif is_time_prompt:
        # 上游给出的具体时间解释原样保留，只在缺失时补当前展示语言的固定提示。
        explanation = state.get("time_range_explanation") or public_prompt_message(
            "time_range_response", display_language,
        )
        logger.info("提示用户指定时间范围", explanation_chars=len(str(explanation)))
        final_result = {
            "success": True, "status": "needs_input", "source": "prompt", "needs_time_range": True,
            "user_query": contexts.request.user_query, "sql": "", "data": [],
            "sql_statements": [],
            "analysis": {"summary": explanation, "insights": [], "recommended_chart_type": "table"},
            "chart": {"type": "none", "option": {}, "status": "not_applicable",
                      "reason": "等待补充参数时不生成图表"},
        }
    elif is_generic_prompt:
        explanation = state.get("input_explanation") or public_prompt_message(
            "needs_input", display_language,
        )
        logger.info("提示用户补充必要输入", explanation_chars=len(str(explanation)))
        final_result = {
            "success": False,
            "status": "needs_input",
            "source": "prompt",
            "needs_input": True,
            "needs_time_range": False,
            # 报表面板只认 error_message，缺了这两个键就会退化成默认文案「查询失败」，
            # 模型给出的具体证据缺口（缺哪张表、缺哪个字段）会被整段丢掉。
            "error_message": explanation,
            "failure_reason": explanation,
            "user_query": contexts.request.user_query,
            "sql": "",
            "data": [],
            "sql_statements": [],
            "analysis": {
                "summary": explanation,
                "insights": [],
                "recommended_chart_type": "table",
            },
            "chart": {"type": "none", "option": {}, "status": "not_applicable",
                      "reason": "等待补充参数时不生成图表"},
        }
    elif multi_source_results and not successful_sources:
        # 只汇总各源的 user_error：它由子图给出、面向用户（缺哪张表、缺哪个字段）。
        # error 含连接串/权限等内部细节，进日志与审计即可，回传给用户会泄露内部信息。
        # 统一给「检查数据源状态和访问权限」则会把模型证据缺口引向数据源故障这个错误方向。
        reasons = [
            str(item.get("user_error", "") or "").strip()
            for item in multi_source_results
            if isinstance(item, dict)
        ]
        detail = "；".join(dict.fromkeys(reason for reason in reasons if reason))[:600]
        logger.info(
            "多源全部失败原因汇总",
            datasource_count=len(multi_source_results),
            has_detail=bool(detail),
        )
        final_result = {
            "success": False,
            "status": "failed",
            "source": "multi_source_query",
            "error_code": "MULTI_SOURCE_FAILED",
            "error_message": detail or public_error_message("MULTI_SOURCE_FAILED", language=display_language),
            "user_query": contexts.request.user_query,
            "sql": "",
            "sql_statements": [],
            "data": [],
            "analysis": state.get("analysis_result", {}) or {},
            "chart": {"type": "none", "option": {}, "status": "not_applicable",
                      "reason": "查询没有可展示的数据"},
        }
    elif state.get("validation_errors"):
        final_result = {
            "success": False, "status": "failed", "source": "sql_query", "error_code": "VALIDATION_FAILED",
            "error_message": public_error_message("VALIDATION_FAILED", language=display_language),
            "user_query": contexts.request.user_query, "sql": "",
            "sql_statements": [], "data": [], "analysis": {}, "chart": {},
        }
    elif state.get("explain_errors"):
        final_result = {
            "success": False, "status": "failed", "source": "sql_query", "error_code": "EXPLAIN_FAILED",
            "error_message": public_error_message("EXPLAIN_FAILED", language=display_language),
            "user_query": contexts.request.user_query, "sql": "",
            "sql_statements": [], "data": [], "analysis": {}, "chart": {},
        }
    else:
        exec_error = state.get("execution_error", "")
        success = not bool(exec_error)
        error_type = contexts.execution.execution_error_type
        error_code = "LLM_UNAVAILABLE" if error_type == "llm_unavailable" else "SQL_EXECUTION_FAILED"
        final_result = {
            "success": success, "status": "success" if success else "failed",
            "source": "sql_query", "session_id": "",
            "user_query": contexts.request.user_query,
            "sql": sql,
            "sql_statements": sql_statements,
            "data": state.get("query_result_sample", []),
            "row_count": state.get("query_result_full_count", 0),
            "truncated": bool(state.get("query_result_truncated", False)),
            "analysis": state.get("analysis_result", {}),
            "chart": state.get("chart_config", {}),
        }
        if exec_error:
            final_result["error_code"] = error_code
            final_result["error_message"] = public_failure_reason(
                error_code, error_type, language=display_language,
            )
            final_result["failure_reason"] = final_result["error_message"]

    if multi_source_results and successful_sources:
        final_result["source"] = "multi_source_query"
        if len(successful_sources) < len(multi_source_results):
            final_result["status"] = "partial"
            final_result["error_code"] = "MULTI_SOURCE_PARTIAL"
            final_result["error_message"] = public_error_message("MULTI_SOURCE_PARTIAL", language=display_language)

    final_result.setdefault("sql_statements", sql_statements)
    from src.config import get_settings
    from src.tools.chart_presentation import column_labels

    # display_language 在节点入口已解析，这里只消费同一个值，保证全节点文案同语言。
    public_analysis = final_result.get("analysis", {}) or {}
    public_rows = final_result.get("data", [])
    final_result["display_language"] = display_language
    final_result["column_labels"] = column_labels(public_rows if isinstance(public_rows, list) else [], public_analysis.get("column_labels") or public_analysis.get("field_descriptions"), display_language)
    final_result["process_summary_enabled"] = get_settings().chat_show_analysis_process
    statistics = state.get("query_result_statistics", {}) or {}
    final_result["masking"] = MaskingMetadata.model_validate(statistics.get("masking", {})).model_dump()
    final_result["supplemental_masking"] = [
        MaskingMetadata.model_validate(item).model_dump()
        for item in statistics.get("supplemental_masking", []) or []
    ] + [
        MaskingMetadata.model_validate(item.get("masking", {})).model_dump()
        for item in state.get("supplemental_evidence", []) or []
        if item.get("success") and (item.get("masking", {}) or {}).get("applied")
    ]
    logger.info(
        "响应脱敏元数据边界",
        primary_fields=len(final_result["masking"]["fields"]),
        supplemental_groups=len(final_result["supplemental_masking"]),
    )
    if not final_result.get("sql") and sql_statements:
        final_result["sql"] = sql

    # 受控摘要只使用状态元数据，原始 reasoning_content 永不进入响应或历史。
    final_result["decision_summary"] = build_decision_summary(state, final_result)
    final_result["artifact"] = build_analysis_artifact(state, final_result)

    # 附加技能与知识库
    final_result["activated_skills"] = state.get("activated_skills", []) or []
    if "activated_knowledge" in state:
        knowledge_value = state.get("activated_knowledge")
        final_result["activated_knowledge"] = (
            knowledge_value
            if isinstance(knowledge_value, str)
            else list(knowledge_value or [])
        )
    else:
        final_result.setdefault("activated_knowledge", "")
    logger.info(
        "响应知识展示写回边界",
        source=final_result.get("source", ""),
        knowledge_source_count=len(final_result["activated_knowledge"])
        if isinstance(final_result["activated_knowledge"], list) else 0,
        state_knowledge_chars=len(str(state.get("long_term_memories_text", "") or "")),
    )
    logger.info(
        "响应知识展示写回完成",
        source=final_result.get("source", ""),
        knowledge_source_count=len(final_result["activated_knowledge"])
        if isinstance(final_result["activated_knowledge"], list) else 0,
    )
    final_result = sanitize_public_output(final_result)

    # 追加对话历史（所有路径共用，含时间提示路径）
    history = []
    for item in state.get("conversation_history", []) or []:
        if isinstance(item, dict):
            compact_item = dict(item)
            compact_item.pop("final_result", None)
            history.append(compact_item)
        else:
            history.append(item)
    if not history:
        msgs = state.get("messages", []) or []
        for msg in msgs:
            if hasattr(msg, 'content') and msg.content:
                role = 'user' if msg.__class__.__name__ == 'HumanMessage' else 'assistant'
                history.append({
                    "turn_id": len(history) + 1,
                    "user_query": msg.content if role == 'user' else '',
                    "generated_sql": '', "execution_success": True,
                    "chart_type": '', "analysis_summary": msg.content if role == 'assistant' else '',
                })
        if history:
            logger.info("对话历史从 messages 复原", turns=len(history))
    analysis = final_result.get("analysis", {}) or state.get("analysis_result", {}) or {}
    query = contexts.request.user_query
    gen_sql = str(final_result.get("sql", "") or "")
    analysis_summary = analysis.get("summary", "")
    new_messages = []
    if query.strip():
        turn_entry = {
            "turn_id": len(history) + 1, "user_query": query,
            "generated_sql": gen_sql,
            "execution_success": is_successful_response(final_result),
            "analysis_summary": analysis_summary,
            "decision_summary": final_result["decision_summary"],
            "chart_type": analysis.get("recommended_chart_type") or state.get("chart_config", {}).get("type", ""),
        }
        history.append(turn_entry)
        logger.info("对话历史已追加", turns=len(history), query=query[:60])
        from langchain_core.messages import AIMessage, HumanMessage
        new_messages = [
            HumanMessage(content=query),
            AIMessage(content=final_result["decision_summary"]),
        ]

    # 写入查询历史
    if query.strip():
        try:
            from src.memory.history_store import get_history_store
            row_count = len(state.get("query_result_sample", []) or [])
            await get_history_store().add(
                user_query=query, datasource=contexts.routing.datasource,
                session_id=contexts.request.session_id,
                generated_sql=gen_sql, success=is_successful_response(final_result),
                row_count=row_count,
                final_result=final_result,
            )
        except Exception as exc:
            logger.error(
                "查询历史写入调度失败",
                session_id=contexts.request.session_id,
                error=str(exc),
                exc_info=True,
            )

    # 仅学习当前身份下成功执行的 SQL，避免把失败语句和安全短路结果污染模板库。
    tenant_id = contexts.request.tenant_id
    user_id = contexts.request.user_id
    evolution_eligible = bool(
        query.strip()
        and gen_sql.strip()
        and tenant_id > 0
        and user_id > 0
        and is_successful_response(final_result)
        and final_result.get("source") in {"sql_query", "multi_source_query"}
    )
    logger.info(
        "成功 SQL 自进化资格判定",
        source=final_result.get("source", ""),
        eligible=evolution_eligible,
        has_query=bool(query.strip()),
        has_sql=bool(gen_sql.strip()),
        tenant_id=tenant_id,
        user_id=user_id,
        successful=is_successful_response(final_result),
    )
    if evolution_eligible:
        try:
            from src.memory.long_term_store import get_long_term_memory_store
            from src.security.tenant_policy import RequestIdentity

            identity = RequestIdentity(
                tenant_id=tenant_id,
                user_id=user_id,
                role=contexts.request.user_role or "analyst",
            )
            memory_store = await get_long_term_memory_store()
            # 语义正确性区分（spec/62 任务 7）：通过 Schema/EXPLAIN 校验的模板标记 verified
            # （confidence 0.9），仅执行成功的模板 confidence 0.5，动态 Few-shot 默认只取 verified。
            semantic_verified = bool(
                getattr(contexts.execution, "sql_valid", False)
                or getattr(contexts.execution, "sql_explain_checked", False)
            )
            await memory_store.save_sql_template(
                query,
                gen_sql,
                contexts.execution.dialect or "unknown",
                verified=semantic_verified,
                identity=identity,
                visibility="private",
            )
            logger.info(
                "成功 SQL 长期记忆写入完成",
                tenant_id=tenant_id,
                user_id=user_id,
                dialect=contexts.execution.dialect or "unknown",
                semantic_verified=semantic_verified,
            )
            try:
                from src.memory.knowledge_evolution import get_knowledge_evolution_service

                evolution = await get_knowledge_evolution_service()
                observation_statements = sql_statements or [{
                    "sql": gen_sql,
                    "dialect": contexts.execution.dialect or "unknown",
                    "datasource": contexts.routing.datasource,
                }]
                for statement in observation_statements:
                    statement_sql = str(statement.get("sql", "") or "").strip()
                    if not statement_sql:
                        continue
                    await evolution.observe_successful_sql(
                        query,
                        statement_sql,
                        str(statement.get("dialect", "") or contexts.execution.dialect or "unknown"),
                        execution_success=True,
                        validated=bool(
                            contexts.execution.sql_valid
                            or contexts.execution.sql_explain_checked
                        ),
                        identity=identity,
                        datasource=str(statement.get("datasource", "") or contexts.routing.datasource),
                    )
                logger.info(
                    "成功 SQL 自进化观察完成",
                    statement_count=len([item for item in observation_statements if str(item.get("sql", "") or "").strip()]),
                )
            except Exception as exc:
                logger.error(
                    "成功 SQL 自进化观察失败",
                    tenant_id=tenant_id,
                    user_id=user_id,
                    error=str(exc),
                    exc_info=True,
                )
        except Exception as exc:
            logger.error(
                "成功 SQL 长期记忆写入失败",
                tenant_id=tenant_id,
                user_id=user_id,
                error=str(exc),
                exc_info=True,
            )

    logger.debug("节点完成", node="build_response", elapsed_ms=round((time.monotonic() - _start) * 1000))
    from src.graph.nodes.prepare_turn import build_turn_snapshot

    snapshot_state = dict(state)
    snapshot_state["conversation_history"] = history
    previous_turn_snapshot = build_turn_snapshot(snapshot_state)
    logger.info(
        "统一结果状态完成",
        status=status_from_response(final_result),
        success=is_successful_response(final_result),
        source=final_result.get("source", ""),
    )
    response_update = {
        "final_response": final_result,
        "conversation_history": history,
        "messages": new_messages,
        "previous_turn_snapshot": previous_turn_snapshot,
    }
    from src.graph.context import build_context_groups

    response_update.update(build_context_groups({**state, **response_update}))
    return response_update
