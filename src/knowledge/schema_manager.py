"""
Schema 缓存管理器 — 三级回退获取表结构。

核心流程:
  get_or_fetch_schema(datasource_name)
    ├─ ① ChromaDB 缓存查询 — 命中且未过期 → 直接返回（毫秒级）
    ├─ ② Markdown 文档加载 — [Phase 1 桩] 返回空
    └─ ③ DB 系统表内省 — introspect_database() → 写入缓存 → 返回

缓存策略:
  - auto_introspect 来源默认 TTL=7 天
  - manual_doc 来源 TTL=0（永不过期）
  - 过期条目自动触发重新内省
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from src.knowledge.models import (
    AUTO_TTL_SECONDS,
    KnowledgeEntry,
    KnowledgeSource,
    source_priority,
)
from src.logging_config import get_logger

logger = get_logger(__name__)

# 请求级 JOIN 补全路径传递（spec/62 任务 5）：_filter_relevant_tables 产出，
# retrieve_schema_node 在同一任务内读取后写入 state.schema_join_paths。
_REQUEST_JOIN_PATHS: ContextVar[tuple[Any, ...]] = ContextVar(
    "schema_request_join_paths", default=()
)


# 方法作用：写入当前请求的 JOIN 补全路径。
# Args: paths - SchemaJoinPath 元组（可为空）。
# Returns: 无返回值。
def _set_request_join_paths(paths: tuple[Any, ...]) -> None:
    _REQUEST_JOIN_PATHS.set(tuple(paths))


# 方法作用：读取当前请求的 JOIN 补全路径。
# Args: 无。
# Returns: SchemaJoinPath 列表（请求外或 baseline 模式为空）。
def get_request_join_paths() -> list[Any]:
    return list(_REQUEST_JOIN_PATHS.get())

# 中文业务词到表名标识符片段的映射，用作语义检索之外的确定性兜底通道。
# 向量模型是英文句子相似度模型（all-MiniLM-L6-v2），对中文 query 的排序接近噪声：
# 实测「广告归因收入与订单净销售额的对比」的语义 top-20 全是 weather / tourism /
# consumer_trends 类表，真正相关的 insight_order_attribution 连前 50 都进不去，
# 模型据此判定「白名单中不存在广告归因事实表」而拒绝生成 SQL。
# 只匹配表名：列名匹配会让 125 张带 region_code 的表被一次全捞回来，反而失效。
_TABLE_LEXICAL_HINTS: dict[str, tuple[str, ...]] = {
    "归因": ("attribut",),
    "广告": ("ad_", "ads", "campaign", "creative", "placement", "impression"),
    "订单": ("order",),
    "销售": ("sale", "revenue", "spending", "order"),
    "地区": ("region",),
    "区域": ("region",),
    "渠道": ("channel",),
    "情景": ("scenario",),
    "配送": ("delivery", "shipment", "freight"),
    "履约": ("fulfillment", "delivery"),
    "运输": ("transport", "carrier", "trip", "vehicle"),
    "库存": ("inventory", "stock"),
    "仓储": ("warehouse", "bin_location", "putaway"),
    "采购": ("purchase", "sourcing", "supplier"),
    "成本": ("cost",),
    "发票": ("invoice",),
    "退款": ("refund",),
    "退货": ("return",),
    "预算": ("budget",),
    "费用": ("expense", "charge"),
    "财务": ("finance",),
    "客户": ("customer",),
    "会员": ("member", "loyalty"),
    "促销": ("promotion", "discount", "markdown", "coupon"),
    "价格": ("price",),
    "气温": ("weather", "temperature"),
    "景气": ("market_indices", "economic_indicator", "confidence"),
    "缺货": ("stock", "replenish", "safety_stock"),
    "支付": ("payment",),
    "时效": ("delivery_slot", "shipment"),
    "品类": ("category", "assortment"),
    "供应商": ("supplier", "vendor"),
    "活动": ("campaign", "promotion", "event"),
    "点击": ("click", "search"),
    "转化": ("conversion", "funnel"),
    "实验": ("experiment", "variant"),
    # 总账/会计口径：实机「试算平衡」单元（核对总账凭证借贷差额）踩的正是上面
    # 广告归因同一个坑——语义 top-50 里没有 finance_journals/finance_journal_lines/
    # finance_trial_balances，模型据此判定「白名单中不存在借贷分录表」直接拒绝生成 SQL。
    # 片段按财务库实测命中数收敛：journal=2 张、trial_balance=1 张、account=3 张。
    "总账": ("journal", "ledger", "trial_balance"),
    "凭证": ("journal", "voucher"),
    "分录": ("journal", "entry"),
    "试算": ("trial_balance",),
    "借贷": ("journal", "trial_balance"),
    "余额": ("balance", "trial_balance"),
    "科目": ("account",),
    "会计期": ("period", "journal"),
    # 人力口径：实机「人力成本」单元（按员工/项目/工时/薪酬聚合）同样因为无中文映射
    # 落进 hit_fragment_count=0，模型看不到 workforce_timesheets / workforce_payroll /
    # workforce_engagement_surveys，直接返回空 SQL 拒绝生成。
    "员工": ("employee",),
    "人力": ("workforce", "payroll", "labour", "labor"),
    "工时": ("timesheet", "overtime"),
    "薪酬": ("payroll", "salary", "compensation"),
    "工资": ("payroll", "salary"),
    "部门": ("department",),
    "敬业度": ("engagement", "survey"),
    "调查": ("survey",),
    # 会员价值分层口径：实机 run_id=cc74fa66-a0f1-4242-8f0f-e1b1d09bcdea 的
    # customer_member 单元失败，问题为「按 RFM 分层统计客户规模与消费贡献，分析流失
    # 信号分布、生命周期价值分层，以及会员权益的发放与核销规模对比」。retail_rfm_scores /
    # retail_lifetime_values / retail_churn_signals / retail_benefit_grants 在 MySQL
    # Schema 里都真实存在，但 RFM、流失、生命周期价值、权益发放四个概念都没有词面映射，
    # 命中片段只剩 客户/会员 三个片段（表名不含 customer/member），模型据残缺白名单
    # 判定「不存在 RFM / 流失 / 生命周期价值事实表」直接拒绝生成 SQL。
    # 发放与核销必须各自成片段：retail 库中 benefit_* 有 6 张表，若只加宽泛的 benefit，
    # _LEXICAL_PER_FRAGMENT=3 会让 benefit_rules / benefit_catalog / benefit_grants
    # 先占满配额，把更长的 retail_benefit_redemptions 挤出去。
    "RFM": ("rfm",),
    "rfm": ("rfm",),
    "生命周期": ("lifetime", "ltv"),
    "LTV": ("ltv", "lifetime_value"),
    "ltv": ("ltv",),
    "流失": ("churn",),
    "权益": ("benefit",),
    "发放": ("grant",),
    "核销": ("redemption",),
    # 定价与降价口径：实机 run_id=517e0f12-e56a-4f83-82e4-4993aace1d0e 的
    # price_promotion 单元失败，问题为「对比不同定价区域的折扣深度与销量弹性，识别
    # 毛利告警商品，并评估降价计划对清库存的实际贡献，时间范围为去年」。
    # retail_price_zones / retail_price_elasticities / retail_margin_alerts /
    # retail_markdown_plans / retail_markdown_items / retail_order_items /
    # retail_products 在 MySQL Schema 里全部真实存在，但「定价、折扣、弹性、毛利、
    # 告警、降价、商品」七个概念都没有词面映射：片段只由「区域」「库存」产出
    # region / inventory / stock 三组（hit_fragment_count=3），七张核心表一张都没进
    # 白名单，模型据此回答「这些表不在本数据源白名单」并返回空 SQL。
    # 片段一律取业务组合词而非 price / markdown 这类宽泛词：宽泛词会先被同前缀的
    # 干扰表占满 _LEXICAL_PER_FRAGMENT=3 的配额（markdown_* 就有多张），
    # 把真正的主表挤出去。商品用 product 是因为同片段内按表名长度升序排序，
    # retail_products 恒为最短名，干扰表 retail_product_* 挤不掉它。
    "定价": ("price_zone", "price_elasticit"),
    "弹性": ("price_elasticit",),
    "销量": ("order_item",),
    "毛利": ("margin_alert",),
    "告警": ("margin_alert",),
    "折扣": ("markdown_plan", "markdown_item"),
    "降价": ("markdown_plan", "markdown_item"),
    "商品": ("product",),
}


class SchemaManager:
    """
    Schema 缓存管理器。

    无论有没有预先准备文档，保证调用者总能拿到完整的表结构信息。
    通过 ChromaDB 缓存避免重复查询 INFORMATION_SCHEMA。
    """

    def __init__(self, datasource_cache: Any | None = None) -> None:
        """初始化 Schema 管理器及连接级共享缓存。

        Args:
            datasource_cache: 可选缓存后端，测试和定制部署可显式注入。

        Returns:
            无返回值。
        """
        logger.debug(
            "初始化 SchemaManager 入口",
            injected_cache=datasource_cache is not None,
        )
        if datasource_cache is None:
            from src.knowledge.datasource_cache import get_datasource_cache

            datasource_cache = get_datasource_cache()
        self._datasource_cache = datasource_cache
        logger.info(
            "初始化 SchemaManager 完成",
            cache_backend=type(self._datasource_cache).__name__,
        )

    # ── 公开接口 ──────────────────────────────────────

    # 方法作用：按连接级缓存、向量缓存和实时内省三级回退获取 Schema。
    # Args: datasource_name - 数据源名称；user_query - 可选语义筛选问题；tenant_id - 可选显式租户 ID。
    # Returns: 当前数据源的 SchemaSnapshot，无法获取时返回空快照。
    async def get_or_fetch_schema(
        self,
        datasource_name: str,
        user_query: str = "",
        *,
        tenant_id: int | None = None,
    ):
        """
        获取 Schema 的主入口 — 三级回退。

        当 user_query 提供且表数量超过阈值时，自动启用语义搜索 + FK 扩张，
        避免将数千张表全部塞入 LLM prompt。

        返回: SchemaSnapshot（永远不为 None，最差返回空快照）
        """
        logger.debug(
            "获取 Schema 入口",
            datasource=datasource_name,
            has_query=bool(user_query),
            tenant_id=tenant_id,
        )
        tenant_kwargs = {"tenant_id": int(tenant_id)} if tenant_id is not None else {}
        datasource = await self._resolve_datasource(datasource_name, **tenant_kwargs)
        from src.app_context import get_app_context
        sync_service = get_app_context().get_resource("schema_sync")
        if sync_service is not None and datasource is not None:
            published = await sync_service.apply_snapshot(datasource)
            if published is not None:
                logger.debug("Schema 已发布快照读取边界", datasource=datasource_name, tenant_id=tenant_id, table_count=len(published.tables))
                doc_entries = self._load_from_docs(datasource_name)
                if doc_entries:
                    # 文档覆盖只作用于当前请求，不写回其他 Worker 共用的规范快照。
                    automatic = self._snapshot_to_entries(datasource_name, published, **tenant_kwargs)
                    published = self._build_snapshot(self._merge_entries(doc_entries, automatic))
                logger.debug("Schema 已发布快照文档合并完成", datasource=datasource_name, document_count=len(doc_entries))
                if user_query:
                    published = await self._filter_relevant_tables(published, user_query, datasource_name, **tenant_kwargs)
                return published
        fingerprint = ""
        if datasource is not None:
            from src.knowledge.datasource_cache import build_connection_fingerprint

            fingerprint = build_connection_fingerprint(datasource)

        # ① 查连接级精确缓存，不按用户、会话或显示名称切分
        shared_cached = await self._read_shared_cache(fingerprint)
        doc_entries = self._load_from_docs(datasource_name)
        if shared_cached and self._entries_complete(shared_cached):
            rebound = self._rebind_entries(
                shared_cached,
                datasource_name,
                **tenant_kwargs,
            )
            merged = self._merge_entries(doc_entries, rebound)
            logger.debug(
                "Schema 连接级共享缓存命中",
                datasource=datasource_name,
                fingerprint=fingerprint[:12],
                entries=len(shared_cached),
            )
            snapshot = self._build_snapshot(merged)
            if user_query:
                snapshot = await self._filter_relevant_tables(
                    snapshot, user_query, datasource_name, **tenant_kwargs,
                )
            logger.debug(
                "获取 Schema 完成",
                datasource=datasource_name,
                source="shared_cache",
                tables=len(snapshot.tables),
            )
            return snapshot
        if shared_cached:
            logger.warning(
                "Schema 连接级共享缓存不完整，触发刷新",
                datasource=datasource_name,
                fingerprint=fingerprint[:12],
            )
            await self._delete_shared_cache(fingerprint)

        # ② 兼容旧 VectorStore 缓存，并在命中后迁移到连接级缓存
        cached = await self._query_cache(datasource_name, **tenant_kwargs)
        if cached and not self._any_expired(cached):
            if self._entries_complete(cached):
                logger.debug("Schema 缓存命中", datasource=datasource_name, entries=len(cached))
                await self._write_shared_cache(fingerprint, cached)
                snapshot = self._build_snapshot(cached)
                if user_query:
                    snapshot = await self._filter_relevant_tables(
                        snapshot, user_query, datasource_name, **tenant_kwargs,
                    )
                logger.debug(
                    "获取 Schema 完成",
                    datasource=datasource_name,
                    source="vector_cache",
                    tables=len(snapshot.tables),
                )
                return snapshot
            logger.warning(
                "Schema 缓存缺少字段，触发内省刷新",
                datasource=datasource_name,
            )

        if cached:
            logger.info("Schema 缓存部分过期，触发内省刷新", datasource=datasource_name)

        # ③ DB 内省，文档条目只参与当前知识合并，不写入跨用户精确缓存
        logger.info("Schema 缓存未命中，触发 DB 内省", datasource=datasource_name)
        introspected = await self._introspect_from_db(datasource_name, **tenant_kwargs)

        # 合并：文档优先于自动内省
        merged = self._merge_entries(doc_entries, introspected)
        if merged:
            await self._upsert_to_cache(merged)
            await self._write_shared_cache(fingerprint, introspected)
            merged_ids = {entry.id for entry in merged}
            stale_ids = sorted(entry.id for entry in cached if entry.id not in merged_ids)
            if stale_ids:
                try:
                    from src.memory.vector_store import get_vector_store
                    store = await get_vector_store()
                    deleted = await store.delete_by_ids(stale_ids)
                    logger.info(
                        "Schema 孤儿缓存清理完成",
                        datasource=datasource_name,
                        stale_count=len(stale_ids),
                        deleted=deleted,
                    )
                except Exception as exc:
                    logger.error(
                        "Schema 孤儿缓存清理失败",
                        datasource=datasource_name,
                        stale_count=len(stale_ids),
                        error=str(exc),
                        exc_info=True,
                    )

        result = merged or cached or []
        snapshot = self._build_snapshot(result)
        if user_query:
            snapshot = await self._filter_relevant_tables(
                snapshot, user_query, datasource_name, **tenant_kwargs,
            )
        logger.debug(
            "获取 Schema 完成",
            datasource=datasource_name,
            source="database" if introspected else "fallback",
            tables=len(snapshot.tables),
        )
        return snapshot

    async def _resolve_datasource(
        self,
        datasource_name: str,
        *,
        tenant_id: int | None = None,
    ):
        """解析当前数据源配置以生成连接级缓存身份。

        Args:
            datasource_name: 数据源显示名称。

        Returns:
            DataSourceConfig；解析失败时返回 None 并由旧缓存或内省链路处理。
        """
        logger.debug("解析共享缓存数据源入口", datasource=datasource_name)
        try:
            from src.datasource.registry import get_registry

            self._ensure_external_provider()
            resolver = get_registry().resolve_or_none
            datasource = (
                await resolver(datasource_name, tenant_id=tenant_id)
                if tenant_id is not None
                else await resolver(datasource_name)
            )
            logger.debug(
                "解析共享缓存数据源完成",
                datasource=datasource_name,
                found=datasource is not None,
            )
            return datasource
        except Exception as exc:
            logger.error(
                "解析共享缓存数据源失败，降级旧缓存链路",
                datasource=datasource_name,
                error=str(exc),
                exc_info=True,
            )
            return None

    async def _read_shared_cache(self, fingerprint: str) -> list[KnowledgeEntry]:
        """读取连接级共享缓存并将后端异常降级为 miss。

        Args:
            fingerprint: 连接指纹；空字符串表示无法建立连接身份。

        Returns:
            缓存知识条目；未命中或异常时返回空列表。
        """
        logger.debug("读取连接级共享缓存入口", fingerprint=fingerprint[:12])
        if not fingerprint:
            logger.debug("读取连接级共享缓存跳过", reason="无连接指纹")
            return []
        try:
            entries = await self._datasource_cache.get(fingerprint)
            result = entries or []
            logger.debug(
                "读取连接级共享缓存完成",
                fingerprint=fingerprint[:12],
                entry_count=len(result),
            )
            return result
        except Exception as exc:
            logger.error(
                "读取连接级共享缓存失败，降级旧缓存链路",
                fingerprint=fingerprint[:12],
                error=str(exc),
                exc_info=True,
            )
            return []

    async def _write_shared_cache(
        self, fingerprint: str, entries: list[KnowledgeEntry],
    ) -> None:
        """写入仅含数据库派生元数据的连接级共享缓存。

        Args:
            fingerprint: 连接指纹。
            entries: DB 内省或旧缓存中的知识条目。

        Returns:
            无返回值；缓存故障只记录日志，不阻断分析链路。
        """
        logger.debug(
            "写入连接级共享缓存入口",
            fingerprint=fingerprint[:12],
            entry_count=len(entries),
        )
        if not fingerprint or not entries:
            logger.debug(
                "写入连接级共享缓存跳过",
                reason="无连接指纹或条目为空",
            )
            return
        shareable_sources = {
            KnowledgeSource.AUTO_INTROSPECT,
            KnowledgeSource.DB_COMMENT,
            KnowledgeSource.ORM_MODEL,
        }
        shareable = [entry for entry in entries if entry.source in shareable_sources]
        if not shareable:
            logger.debug("写入连接级共享缓存跳过", reason="无可共享数据库元数据")
            return
        sanitized = self._sanitize_shared_entries(shareable)
        try:
            await self._datasource_cache.set(fingerprint, sanitized)
            logger.debug(
                "写入连接级共享缓存完成",
                fingerprint=fingerprint[:12],
                entry_count=len(sanitized),
            )
        except Exception as exc:
            logger.error(
                "写入连接级共享缓存失败，继续当前请求",
                fingerprint=fingerprint[:12],
                error=str(exc),
                exc_info=True,
            )

    async def _delete_shared_cache(self, fingerprint: str) -> None:
        """删除连接级共享缓存并将后端故障限制在刷新边界。

        Args:
            fingerprint: 连接指纹。

        Returns:
            无返回值。
        """
        logger.debug("删除连接级共享缓存入口", fingerprint=fingerprint[:12])
        if not fingerprint:
            logger.debug("删除连接级共享缓存跳过", reason="无连接指纹")
            return
        try:
            deleted = await self._datasource_cache.delete(fingerprint)
            logger.debug(
                "删除连接级共享缓存完成",
                fingerprint=fingerprint[:12],
                deleted=deleted,
            )
        except Exception as exc:
            logger.error(
                "删除连接级共享缓存失败，继续刷新",
                fingerprint=fingerprint[:12],
                error=str(exc),
                exc_info=True,
            )

    def _entries_complete(self, entries: list[KnowledgeEntry]) -> bool:
        """检查缓存中每张表是否至少包含一个字段条目。

        Args:
            entries: 待检查的 Schema 知识条目。

        Returns:
            条目未过期且表字段完整时返回 True。
        """
        logger.debug("检查 Schema 缓存完整性入口", entry_count=len(entries))
        if not entries or self._any_expired(entries):
            logger.debug("检查 Schema 缓存完整性完成", complete=False, reason="空或过期")
            return False
        table_names = {
            entry.table_name for entry in entries
            if entry.category == "table" and entry.table_name
        }
        column_tables = {
            entry.table_name for entry in entries
            if entry.category == "column" and entry.table_name
        }
        complete = bool(table_names) and not (table_names - column_tables)
        logger.debug(
            "检查 Schema 缓存完整性完成",
            complete=complete,
            table_count=len(table_names),
            missing_columns=len(table_names - column_tables),
        )
        return complete

    def _sanitize_shared_entries(
        self, entries: list[KnowledgeEntry],
    ) -> list[KnowledgeEntry]:
        """移除用户、租户、别名信息后生成可跨请求共享的条目。

        Args:
            entries: 当前请求上下文中的知识条目。

        Returns:
            仅保留数据库派生内容的条目副本。
        """
        logger.debug("清理共享缓存条目入口", entry_count=len(entries))
        result: list[KnowledgeEntry] = []
        for entry in entries:
            metadata = dict(entry.metadata)
            for key in ("datasource", "owner_user_id", "tenant_id", "visibility"):
                metadata.pop(key, None)
            if entry.category == "table":
                entry_id = f"table:shared.{entry.table_name}"
            elif entry.category == "column":
                entry_id = f"column:shared.{entry.table_name}.{entry.column_name}"
            else:
                continue
            result.append(replace(entry, id=entry_id, metadata=metadata))
        logger.debug("清理共享缓存条目完成", entry_count=len(result))
        return result

    # 方法作用：把连接级共享条目重新绑定到当前别名和租户分区。
    # Args: self - SchemaManager 实例；entries - 共享缓存条目；datasource_name - 当前数据源别名；tenant_id - 可选显式租户 ID。
    # Returns: 已写入当前安全上下文的 Schema 条目列表。
    def _rebind_entries(
        self,
        entries: list[KnowledgeEntry],
        datasource_name: str,
        *,
        tenant_id: int | None = None,
    ) -> list[KnowledgeEntry]:
        """将共享条目绑定到当前别名和安全上下文用于向量索引。

        Args:
            entries: 不含用户身份的共享缓存条目。
            datasource_name: 当前请求使用的数据源显示名称。

        Returns:
            可写入当前 VectorStore 分区的条目副本。
        """
        logger.debug(
            "绑定共享缓存条目入口",
            datasource=datasource_name,
            entry_count=len(entries),
            tenant_id=tenant_id,
        )
        effective_tenant_id = (
            self._current_tenant_id() if tenant_id is None else int(tenant_id)
        )
        result: list[KnowledgeEntry] = []
        for entry in entries:
            metadata = dict(entry.metadata)
            metadata.update({
                "datasource": datasource_name,
                "tenant_id": effective_tenant_id,
                "owner_user_id": self._current_user_id(),
                "visibility": "tenant",
            })
            if entry.category == "table":
                entry_id = self._scoped_entry_id(
                    "table", datasource_name, entry.table_name,
                    tenant_id=effective_tenant_id,
                )
            elif entry.category == "column":
                entry_id = self._scoped_entry_id(
                    "column", datasource_name, entry.table_name, entry.column_name,
                    tenant_id=effective_tenant_id,
                )
            else:
                continue
            result.append(replace(entry, id=entry_id, metadata=metadata))
        logger.debug(
            "绑定共享缓存条目完成",
            datasource=datasource_name,
            entry_count=len(result),
        )
        return result

    # ── 私有：缓存查询 ─────────────────────────────────

    async def _query_cache(
        self,
        datasource_name: str,
        *,
        tenant_id: int | None = None,
    ) -> list[KnowledgeEntry]:
        """从向量存储检索指定数据源的所有知识条目。"""
        logger.debug("查询 Schema 缓存入口", datasource=datasource_name)
        try:
            from src.memory.vector_store import get_vector_store
            store = await get_vector_store()
            filters = {
                "table_name": {"$ne": ""},
                "datasource": datasource_name,
                "visibility": "tenant",
            }
            from src.app_context import get_tenant_policy
            if get_tenant_policy().knowledge_isolation_enabled:
                filters["tenant_id"] = (
                    self._current_tenant_id()
                    if tenant_id is None
                    else int(tenant_id)
                )
            results = await store.get_by_filter(
                filters, limit=10000)
            entries = []
            for r in results:
                if not self._belongs_to_datasource(r.id, datasource_name):
                    continue
                metadata = dict(r.metadata or {})
                try:
                    import json
                    metadata.update(json.loads(metadata.get("meta_json", "{}")))
                except (TypeError, ValueError):
                    logger.warning("Schema 缓存元数据解析失败", entry_id=r.id)
                raw_entry = {
                    "id": r.id,
                    "content": r.content,
                    **metadata,
                    "meta_json": metadata.get("meta_json", "{}"),
                }
                entries.append(KnowledgeEntry.from_dict(raw_entry))
            logger.debug(
                "查询 Schema 缓存完成",
                datasource=datasource_name,
                count=len(entries),
                source_filtered=True,
            )
            return entries
        except Exception as exc:
            logger.error("向量存储缓存查询失败，降级到 DB 内省", error=str(exc), exc_info=True)
            return []

    # 方法作用：使用已完成内省的快照原子替换指定数据源的共享和向量缓存。
    # Args: self - SchemaManager 实例；datasource_name - 数据源名称；snapshot - 实时 Schema 快照；tenant_id - 可选显式租户 ID。
    # Returns: 输入的 SchemaSnapshot。
    async def refresh_from_snapshot(
        self,
        datasource_name: str,
        snapshot,
        *,
        tenant_id: int | None = None,
    ):
        logger.debug("使用实时快照刷新 Schema 入口", datasource=datasource_name)
        datasource = await self._resolve_datasource(datasource_name, tenant_id=tenant_id)
        fingerprint = ""
        if datasource is not None:
            from src.knowledge.datasource_cache import build_connection_fingerprint

            fingerprint = build_connection_fingerprint(datasource)
        entries = self._snapshot_to_entries(
            datasource_name,
            snapshot,
            tenant_id=tenant_id,
        )
        # 前置删除已移除，改为按需处理（见下方 if entries 分支）：
        # 非空时直接整体覆盖，避免「删成功、写失败」留下空态；空时仍必须删除旧缓存。
        try:
            from src.memory.vector_store import get_vector_store

            store = await get_vector_store()
            cached = await self._query_cache(datasource_name, tenant_id=tenant_id)
            stale_ids = [entry.id for entry in cached]
            if stale_ids:
                deleted = await store.delete_by_ids(stale_ids)
                logger.debug(
                    "Schema 快照替换旧缓存完成",
                    datasource=datasource_name,
                    deleted=deleted,
                )
        except Exception as exc:
            logger.warning(
                "Schema 快照替换清理失败，继续写入",
                datasource=datasource_name,
                error=str(exc),
                exc_info=True,
            )
        if entries:
            # 先写稳定的连接级缓存（本地原子文件），再做易超时的向量写入。
            # 不放在 finally 里：取消期间 await 本身可能立即被再次取消，靠 finally
            # 保证写入并不可靠；把可靠的一步排到前面才是确定性的保证。
            await self._write_shared_cache(fingerprint, entries)
            await self._upsert_to_cache(entries)
        else:
            # 空结构必须清掉旧自动缓存，否则已删除的表会继续出现在知识检索里。
            await self._delete_shared_cache(fingerprint)
        logger.info(
            "使用实时快照刷新 Schema 完成",
            datasource=datasource_name,
            tables=len(snapshot.tables),
            entries=len(entries),
        )
        return snapshot

    async def refresh(
        self,
        datasource_name: str,
        *,
        tenant_id: int | None = None,
    ):
        """清理指定数据源缓存并执行真实 DB Schema 刷新。

        Args:
            datasource_name: 数据源名称。

        Returns:
            刷新后的 SchemaSnapshot。
        """
        logger.debug("Schema 刷新入口", datasource=datasource_name)
        datasource = await self._resolve_datasource(datasource_name, tenant_id=tenant_id)
        fingerprint = ""
        if datasource is not None:
            from src.knowledge.datasource_cache import build_connection_fingerprint

            fingerprint = build_connection_fingerprint(datasource)
        entries = await self._introspect_from_db(datasource_name, tenant_id=tenant_id)
        await self._delete_shared_cache(fingerprint)
        try:
            from src.memory.vector_store import get_vector_store
            store = await get_vector_store()
            cached = await self._query_cache(datasource_name, tenant_id=tenant_id)
            if cached:
                deleted = await store.delete_by_ids([entry.id for entry in cached])
                logger.debug("Schema 旧缓存已删除", datasource=datasource_name, deleted=deleted)
        except Exception as exc:
            logger.warning("Schema 旧缓存清理失败，继续内省", datasource=datasource_name, error=str(exc))

        if entries:
            await self._upsert_to_cache(entries)
            await self._write_shared_cache(fingerprint, entries)
        snapshot = self._build_snapshot(entries)
        logger.info("Schema 刷新完成", datasource=datasource_name, tables=len(snapshot.tables))
        return snapshot

    # 方法作用：更新当前租户 Schema 缓存中的字段备注。
    # Args: self - SchemaManager 实例；datasource_name - 数据源名称；table_name - 表名；column_name - 字段名；comment - 新备注；tenant_id - 可选显式租户 ID。
    # Returns: 找到并更新字段时返回 True，否则返回 False。
    async def update_column_comment(
        self,
        datasource_name: str,
        table_name: str,
        column_name: str,
        comment: str,
        *,
        tenant_id: int | None = None,
    ) -> bool:
        """更新缓存中的字段备注。

        Args:
            datasource_name: 数据源名称。
            table_name: 表名。
            column_name: 字段名。
            comment: 新备注文本。

        Returns:
            找到并更新字段时返回 True，否则返回 False。
        """
        logger.debug(
            "字段备注更新入口",
            datasource=datasource_name,
            table=table_name,
            column=column_name,
            tenant_id=tenant_id,
        )
        try:
            # Registry 中的 SchemaSnapshot 是 Schema 路由的即时读取源，先同步它再更新向量缓存。
            datasource = await self._resolve_datasource(datasource_name, tenant_id=tenant_id)
            snapshot = getattr(datasource, "schema", None) if datasource is not None else None
            if snapshot is None and datasource is not None:
                snapshot = await self.get_or_fetch_schema(
                    datasource_name,
                    tenant_id=tenant_id,
                )
                datasource.schema = snapshot
            schema_updated = False
            if snapshot is not None:
                for table in snapshot.tables:
                    if table.name != table_name:
                        continue
                    for column in table.columns:
                        if column.name == column_name:
                            column.comment = comment
                            schema_updated = True
                            break
                    if schema_updated:
                        break

            from src.memory.vector_store import VectorEntry, get_vector_store
            store = await get_vector_store()
            entry_id = self._scoped_entry_id(
                "column",
                datasource_name,
                table_name,
                column_name,
                tenant_id=tenant_id,
            )
            entry = await store.get_by_id(entry_id)
            if entry is None:
                if schema_updated:
                    logger.warning(
                        "字段备注向量条目不存在，已保留 Registry 快照更新",
                        entry_id=entry_id,
                    )
                    return True
                logger.warning("字段备注更新目标不存在", entry_id=entry_id)
                return False
            metadata = dict(entry.metadata or {})
            column_type = metadata.get("type", "String")
            entry.metadata = metadata
            entry.content = self._format_column_detail(table_name, column_name, column_type, comment)
            await store.upsert([VectorEntry(entry.id, entry.content, metadata)])
            logger.info(
                "字段备注更新完成",
                entry_id=entry_id,
                schema_updated=schema_updated,
            )
            return schema_updated or entry is not None
        except Exception as exc:
            logger.error("字段备注更新失败", error=str(exc), exc_info=True)
            return False

    def _belongs_to_datasource(self, entry_id: str, datasource_name: str) -> bool:
        """检查 entry id 是否属于指定的数据源。"""
        try:
            _, qualified = entry_id.split(":", 1)
            tenant_prefix, separator, remainder = qualified.partition(":")
            if separator and tenant_prefix.isdigit():
                qualified = remainder
            return qualified.startswith(datasource_name + ".")
        except (ValueError, AttributeError):
            return False

    def _any_expired(self, entries: list[KnowledgeEntry]) -> bool:
        """检查条目列表中是否有已过期的。"""
        return any(e.is_expired() for e in entries)

    # ── 私有：文档加载 ──────────────────────────────────

    def _load_from_docs(self, datasource_name: str) -> list[KnowledgeEntry]:
        """
        从 docs/metrics/ 目录加载 Markdown 文档。

        通过 DocLoader 扫描并解析 YAML frontmatter，
        过滤出 tags 或 tables 中包含当前数据源名称的条目。
        """
        try:
            from src.knowledge.doc_loader import DocLoader

            loader = DocLoader()
            all_entries = loader.scan_and_load()
            return [
                e for e in all_entries
                if datasource_name in (e.tags or []) or datasource_name in (e.metadata.get("tables", []) or [])
            ]
        except Exception as e:
            logger.error("文档加载失败", error=str(e), exc_info=True)
            return []


    # 方法作用：复用启动阶段恢复的外部 Provider，仅在 Registry 为空时从 YAML 懒加载。
    # Args: 无。
    # Returns: 无返回值。
    def _ensure_external_provider(self) -> None:
        """确保外部数据源 Provider 已注册（启动后首次调用时懒加载）。"""
        if getattr(self, "_ext_provider_registered", False):
            return
        try:
            from src.datasource.providers.external import ExternalDataSourceProvider
            from src.datasource.registry import get_registry

            registry = get_registry()
            existing_provider = registry.get_provider("external")
            logger.debug(
                "外部数据源 Provider 注册边界",
                existing=existing_provider is not None,
                existing_type=(
                    type(existing_provider).__name__
                    if existing_provider is not None
                    else ""
                ),
            )
            if existing_provider is not None:
                self._ext_provider_registered = True
                logger.debug(
                    "外部数据源 Provider 已复用",
                    provider_type=type(existing_provider).__name__,
                )
                return

            provider = ExternalDataSourceProvider()
            registry.register_provider("external", provider)
            self._ext_provider_registered = True
            logger.info("外部数据源 Provider 已注册")
        except Exception as e:
            logger.warning("外部数据源 Provider 注册失败", error=str(e))
            self._ext_provider_registered = True  # 不重试

    # ── 私有：DB 内省 ──────────────────────────────────

    # 方法作用：绕过缓存读取实时数据库 Schema，并让权限异常继续传播到治理边界。
    # Args: self - SchemaManager 实例；datasource_name - 数据源名称；tenant_id - 可选显式租户 ID。
    # Returns: 当前数据库的 SchemaSnapshot。
    async def inspect_live_schema(
        self,
        datasource_name: str,
        *,
        tenant_id: int | None = None,
    ):
        from src.datasource.introspection import introspect_database
        from src.datasource.registry import get_registry

        self._ensure_external_provider()
        datasource = await get_registry().resolve(datasource_name, tenant_id=tenant_id)
        if datasource is None:
            raise LookupError(f"数据源 '{datasource_name}' 未找到")

        # 方法作用：统一同步和异步 SQLAlchemy 引擎的元数据查询结果。
        # Args: datasource_config - 数据源配置；sql - 元数据 SQL；params - 绑定参数。
        # Returns: 字典行列表。
        async def executor(datasource_config, sql: str, params: dict):
            import sqlalchemy as sa

            if datasource_config.engine is None:
                raise RuntimeError(f"数据源 {datasource_config.name} 无可用引擎")
            from sqlalchemy.ext.asyncio import AsyncEngine
            if isinstance(datasource_config.engine, AsyncEngine):
                async with datasource_config.engine.connect() as connection:
                    result = await connection.execute(sa.text(sql), params)
                    return [dict(row._mapping) for row in result]
            import asyncio
            from src.knowledge.schema_sync import settle

            # 在线程中执行同步驱动，取消时等待驱动实际退出再释放同步互斥。
            # Args: 无，使用外层明确的数据源和查询参数。
            # Returns: 字典行列表。
            def query_sync() -> list[dict]:
                with datasource_config.engine.connect() as connection:
                    result = connection.execute(sa.text(sql), params)
                    return [dict(row._mapping) for row in result]

            task = asyncio.create_task(asyncio.to_thread(query_sync))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                await settle(asyncio.gather(task, return_exceptions=True))
                raise

        snapshot = await introspect_database(datasource, executor, strict=True)
        logger.info(
            "实时 Schema 内省完成",
            datasource=datasource_name,
            tables=len(snapshot.tables),
        )
        return snapshot

    # 方法作用：将 Schema 权限异常持久化为租户可见的系统告警并累计指标。
    # Args: self - SchemaManager 实例；error - 统一元数据权限异常；tenant_id - 可选显式租户 ID。
    # Returns: 无返回值。
    async def _store_schema_permission_warning(
        self,
        error,
        *,
        tenant_id: int | None = None,
    ) -> None:
        tenant_id = self._current_tenant_id() if tenant_id is None else int(tenant_id)
        owner_user_id = self._current_user_id()
        warning = KnowledgeEntry(
            id=f"warning:schema-permission:{tenant_id}:{error.datasource}",
            content=(
                f"数据源 {error.datasource} 缺少 Schema 元数据读取权限，"
                "请为只读账号授予系统表或 INFORMATION_SCHEMA 查询权限。"
            ),
            source=KnowledgeSource.SYSTEM_WARNING,
            category="system_warning",
            created_at=datetime.now(timezone.utc),
            ttl=24 * 60 * 60,
            metadata={
                "datasource": error.datasource,
                "dialect": error.dialect,
                "operation": error.operation,
                "tenant_id": tenant_id,
                "owner_user_id": owner_user_id,
                "visibility": "tenant",
                "warning_type": "schema_permission",
            },
        )
        await self._upsert_to_cache([warning])
        from src.observability import get_metrics_registry

        get_metrics_registry().record_schema_warning(error.dialect, error.operation)
        logger.warning(
            "Schema 权限告警已持久化",
            datasource=error.datasource,
            dialect=error.dialect,
            operation=error.operation,
            tenant_id=tenant_id,
        )

    async def _introspect_from_db(
        self,
        datasource_name: str,
        *,
        tenant_id: int | None = None,
    ) -> list[KnowledgeEntry]:
        """从数据库系统表自动拉取表结构，转为 KnowledgeEntry 列表。"""
        try:
            snapshot = await self.inspect_live_schema(
                datasource_name,
                tenant_id=tenant_id,
            )
            entries = self._snapshot_to_entries(
                datasource_name,
                snapshot,
                tenant_id=tenant_id,
            )
            logger.info(
                "DB 内省完成",
                datasource=datasource_name,
                tables=len(snapshot.tables) if snapshot else 0,
                entries=len(entries),
            )
            return entries
        except Exception as exc:
            from src.datasource.introspection import MetadataPermissionError

            if isinstance(exc, MetadataPermissionError):
                await self._store_schema_permission_warning(exc, tenant_id=tenant_id)
                return []
            logger.error(
                "DB 内省失败",
                datasource=datasource_name,
                error=str(exc),
                exc_info=True,
            )
            return []

    def _snapshot_to_entries(
        self,
        datasource_name: str,
        snapshot,
        *,
        tenant_id: int | None = None,
    ) -> list[KnowledgeEntry]:
        """将 SchemaSnapshot 转为表级 + 字段级双粒度 KnowledgeEntry 列表。"""
        entries: list[KnowledgeEntry] = []
        now = datetime.now(timezone.utc)
        tenant_id = self._current_tenant_id() if tenant_id is None else int(tenant_id)
        owner_user_id = self._current_user_id()
        logger.debug(
            "Schema 条目身份解析边界",
            datasource=datasource_name,
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
            table_count=len(snapshot.tables) if snapshot else 0,
        )

        for table in (snapshot.tables if snapshot else []):
            columns_desc = ", ".join(
                f"{c.name}({c.type})" for c in (table.columns or [])
            )

            # 表级：用于「找跟订单相关的表」
            entries.append(KnowledgeEntry(
                id=self._scoped_entry_id(
                    "table", datasource_name, table.name, tenant_id=tenant_id,
                ),
                content=self._format_table_summary(
                    table.name, table.description or "", columns_desc
                ),
                source=KnowledgeSource.AUTO_INTROSPECT,
                category="table",
                table_name=table.name,
                created_at=now,
                ttl=AUTO_TTL_SECONDS,
                metadata={
                    "row_count_estimate": table.row_count_estimate or 0,
                    "description": table.description or "",
                    "partition_key": table.partition_key or "",
                    "tags": list(table.tags or []),
                    "datasource": datasource_name,
                    "tenant_id": tenant_id,
                    "owner_user_id": owner_user_id,
                    "visibility": "tenant",
                    "foreign_keys": [
                        {"target_table": r.target_table, "join_key": r.join_key,
                         "relation_type": r.relation_type}
                        for r in (table.relations or [])
                    ],
                },
            ))

            # 字段级：每个字段独立一条，用于精确定位「amount 单位」
            for col in (table.columns or []):
                entries.append(KnowledgeEntry(
                    id=self._scoped_entry_id(
                        "column", datasource_name, table.name, col.name,
                        tenant_id=tenant_id,
                    ),
                    content=self._format_column_detail(
                        table.name, col.name, col.type, col.comment or ""
                    ),
                    source=KnowledgeSource.AUTO_INTROSPECT,
                    category="column",
                    table_name=table.name,
                    column_name=col.name,
                    created_at=now,
                    ttl=AUTO_TTL_SECONDS,
                    metadata={
                        "type": col.type,
                        "comment": col.comment or "",
                        "is_nullable": col.is_nullable,
                        "is_primary_key": col.is_primary_key,
                        "is_indexed": getattr(col, "is_indexed", False),
                        "enum_values": list(col.enum_values or []),
                        # 文本日期列的值格式（内省采样识别）：随缓存往返，
                        # 供 schema 提示标注，避免 TO_DATE 格式串不匹配（ORA-01830/01840）
                        "value_format": getattr(col, "value_format", "") or "",
                        "datasource": datasource_name,
                        "tenant_id": tenant_id,
                        "owner_user_id": owner_user_id,
                        "visibility": "tenant",
                    },
                ))

        return entries

    @staticmethod
    def _current_tenant_id() -> int:
        """获取当前租户 ID，供缓存元数据写入使用。

        Returns:
            当前租户 ID；无请求上下文时返回 1。
        """
        from src.api.auth import get_current_tenant_id

        return get_current_tenant_id()

    @staticmethod
    def _current_user_id() -> int:
        """获取当前用户 ID，供缓存元数据写入使用。

        Returns:
            当前用户 ID；无请求上下文时返回 0。
        """
        from src.api.auth import get_current_user_id

        return get_current_user_id()

    # 方法作用：构建可选租户前缀的稳定 Schema 条目标识。
    # Args: self - SchemaManager 实例；category - 条目类别；datasource_name - 数据源名；table_name - 表名；column_name - 可选字段名；tenant_id - 已解析租户 ID。
    # Returns: 单租户兼容或多租户隔离的条目 ID。
    def _scoped_entry_id(
        self,
        category: str,
        datasource_name: str,
        table_name: str,
        column_name: str = "",
        *,
        tenant_id: int | None = None,
    ) -> str:
        """构建租户隔离的 Schema 条目 ID，单租户模式保持旧格式兼容。"""
        from src.app_context import get_tenant_policy

        effective_tenant_id = (
            self._current_tenant_id() if tenant_id is None else int(tenant_id)
        )
        tenant_prefix = (
            f"{effective_tenant_id}:"
            if get_tenant_policy().knowledge_isolation_enabled
            else ""
        )
        suffix = f"{datasource_name}.{table_name}"
        if column_name:
            suffix += f".{column_name}"
        return f"{category}:{tenant_prefix}{suffix}"

    # ── 私有：缓存写入 ──────────────────────────────────

    async def _upsert_to_cache(self, entries: list[KnowledgeEntry]) -> None:
        """将 KnowledgeEntry 批量写入向量存储。"""
        logger.debug("写入 Schema 缓存入口", count=len(entries))
        if not entries:
            logger.debug("写入 Schema 缓存跳过", reason="条目为空")
            return
        try:
            from src.memory.vector_store import VectorEntry, get_vector_store
            store = await get_vector_store()
            vec_entries = []
            for entry in entries:
                metadata = entry.to_dict()
                datasource = str(entry.metadata.get("datasource", ""))
                if not datasource and ":" in entry.id and "." in entry.id:
                    datasource = entry.id.split(":", 1)[1].split(".", 1)[0]
                metadata["datasource"] = datasource
                vec_entries.append(VectorEntry(
                    id=entry.id,
                    content=entry.content,
                    metadata=metadata,
                ))
            await store.upsert(vec_entries)
            logger.info("向量存储缓存写入完成", count=len(entries))
        except Exception as exc:
            logger.error("向量存储缓存写入失败", error=str(exc), exc_info=True)

    # ── 私有：条目合并 ──────────────────────────────────

    def _merge_entries(
        self, doc_entries: list[KnowledgeEntry], auto_entries: list[KnowledgeEntry]
    ) -> list[KnowledgeEntry]:
        """合并文档条目和自动内省条目，相同 ID 时文档优先（优先级更高）。"""
        merged: dict[str, KnowledgeEntry] = {}
        for e in auto_entries:
            merged[e.id] = e
        for e in doc_entries:
            if e.id in merged:
                if source_priority(e.source) <= source_priority(merged[e.id].source):
                    merged[e.id] = e
            else:
                merged[e.id] = e
        return list(merged.values())

    # ── 私有：SchemaSnapshot 组装 ───────────────────────

    def _build_snapshot(self, entries: list[KnowledgeEntry]):
        """将 KnowledgeEntry 列表组装为 SchemaSnapshot。"""
        from src.datasource.schema_snapshot import (
            ColumnInfo,
            SchemaSnapshot,
            TableRelation,
            TableSchema,
        )

        # 按表名分组
        table_entries: dict[str, KnowledgeEntry] = {}
        column_entries: dict[str, list[KnowledgeEntry]] = {}

        for e in entries:
            if e.category == "table":
                table_entries[e.table_name] = e
            elif e.category == "column":
                column_entries.setdefault(e.table_name, []).append(e)

        tables: list[TableSchema] = []
        for t_name, t_entry in table_entries.items():
            cols = column_entries.get(t_name, [])
            columns = [
                ColumnInfo(
                    name=c.column_name,
                    type=c.metadata.get("type", "String"),
                    comment=c.metadata.get("comment", "") or "",
                    is_nullable=c.metadata.get("is_nullable", True),
                    is_primary_key=c.metadata.get("is_primary_key", False),
                    is_indexed=c.metadata.get("is_indexed", False),
                    enum_values=list(c.metadata.get("enum_values", []) or []),
                    # 旧缓存无此字段时回退空串（不标注格式，行为与从前一致）
                    value_format=c.metadata.get("value_format", "") or "",
                )
                for c in cols
            ]
            # 从缓存恢复 FK 关系（兼容旧缓存无 foreign_keys 字段）
            relations = []
            for fk in t_entry.metadata.get("foreign_keys", []) or []:
                relations.append(TableRelation(
                    target_table=fk.get("target_table", ""),
                    join_key=fk.get("join_key", ""),
                    relation_type=fk.get("relation_type", "many_to_one"),
                ))
            tables.append(TableSchema(
                name=t_name,
                description=t_entry.content.split(" - ", 1)[-1] if " - " in t_entry.content else "",
                columns=columns,
                relations=relations,
                row_count_estimate=int(t_entry.metadata.get("row_count_estimate", 0)),
                partition_key=str(t_entry.metadata.get("partition_key", "") or ""),
                tags=list(t_entry.metadata.get("tags", []) or []),
            ))

        return SchemaSnapshot(tables=tables)

    # ── 语义搜索 + FK 扩张 ─────────────────────────────

    # 表数量超过此阈值时触发语义筛选
    _FILTER_THRESHOLD: int = 30
    # 语义搜索返回的候选表数量
    _SEMANTIC_TOP_K: int = 20
    # 词面通道最多补入的表数，避免宽泛词（如「订单」）一次捞回整个数据源。
    _LEXICAL_TOP_K: int = 20
    # 单个片段最多贡献几张文，防止 supplier 这类宽泛片段把配额吃光、
    # 挤掉 shipment / inventory 等同样命中但数量少的片段。
    _LEXICAL_PER_FRAGMENT: int = 3

    # 方法作用：按查询语义和外键关系筛选大规模 Schema，并保持租户过滤。
    # Args: self - SchemaManager 实例；snapshot - 完整 Schema；user_query - 用户问题；datasource_name - 数据源名称；tenant_id - 可选显式租户 ID。
    # Returns: 筛选后的 SchemaSnapshot。
    async def _filter_relevant_tables(
        self,
        snapshot,
        user_query: str,
        datasource_name: str,
        *,
        tenant_id: int | None = None,
    ):
        """语义搜索 + FK 图扩张，从大量表中筛选与查询相关的子集。

        hybrid 模式（spec/62）：走多通道混合筛选并输出 JOIN 路径；
        baseline 模式或混合筛选异常时回退原有管线，行为保持兼容。
        """
        tables = snapshot.tables if snapshot else []
        if len(tables) <= self._FILTER_THRESHOLD:
            logger.debug("表数量未超阈值，跳过筛选", table_count=len(tables),
                        threshold=self._FILTER_THRESHOLD)
            _set_request_join_paths(())
            return snapshot

        from src.knowledge.retrieval import _resolve_retrieval_mode

        mode = _resolve_retrieval_mode()
        if mode != "baseline":
            try:
                hybrid_snapshot, join_paths = await self._hybrid_filter_tables(
                    snapshot, user_query, datasource_name, mode, tenant_id=tenant_id
                )
                _set_request_join_paths(tuple(join_paths))
                return hybrid_snapshot
            except Exception as exc:
                logger.warning(
                    "混合 Schema 筛选失败，回退 baseline 管线",
                    error=type(exc).__name__,
                    reason=str(exc)[:120],
                )
        _set_request_join_paths(())

        # ① 构建 FK 图（用于后续扩张）
        fk_graph = self._build_fk_graph(tables)

        # ② 语义搜索相关表
        matched_names = await self._semantic_search_tables(
            user_query,
            datasource_name,
            tables,
            tenant_id=tenant_id,
        )
        logger.debug("语义搜索完成", matched=len(matched_names),
                    tables=sorted(matched_names))

        # ③ FK 图扩张：包含与匹配表有 FK 关系的表（1-hop）
        expanded = self._expand_fk_neighbors(matched_names, fk_graph)
        added = expanded - matched_names
        if added:
            logger.debug("FK 扩张", added_tables=sorted(added),
                        added_count=len(added))

        # ③.5 词面通道：英文 embedding 对中文 query 的语义排序接近噪声，
        # 用中文业务词直连表名把明显相关的表补回候选。
        lexical = self._lexical_hit_tables(user_query, tables)
        added_lexical = lexical - expanded
        if added_lexical:
            logger.debug("词面命中扩张", added_tables=sorted(added_lexical),
                        added_count=len(added_lexical))
        expanded |= lexical

        # ④ 构建筛选后的快照
        all_selected = {t.lower() for t in expanded}
        filtered_tables = [t for t in tables if t.name.lower() in all_selected]
        from src.datasource.schema_snapshot import SchemaSnapshot
        logger.debug("表筛选完成", total=len(tables), selected=len(filtered_tables),
                    filtered_out=len(tables) - len(filtered_tables))
        return SchemaSnapshot(tables=filtered_tables)

    # 方法作用：按中文业务词映射到表名片段，确定性补回语义检索漏掉的表。
    # Args: user_query - 用户问题；tables - 完整授权表列表。
    # Returns: 命中的表名集合（小写），最多 _LEXICAL_TOP_K 张。
    @staticmethod
    def _lexical_hit_tables(user_query: str, tables: list) -> set[str]:
        logger.debug("词面命中通道入口", query=user_query[:60], table_count=len(tables))
        fragments = [
            fragment
            for chinese, english in _TABLE_LEXICAL_HINTS.items()
            if chinese in user_query
            for fragment in english
        ]
        if not fragments:
            logger.debug("词面命中通道跳过", reason="query 未命中任何业务词")
            return set()
        per_fragment: dict[str, set[str]] = {}
        for fragment in fragments:
            hit = {
                str(getattr(table, "name", "") or "").strip().lower()
                for table in tables
                if fragment in str(getattr(table, "name", "") or "").lower()
            }
            hit.discard("")
            if hit:
                # 同片段内按表名长度升序：主表名通常更短
                # （finance_budgets < finance_budget_actuals），避免明细表挤掉主表。
                ranked = sorted(hit, key=lambda name: (len(name), name))
                per_fragment[fragment] = set(ranked[:SchemaManager._LEXICAL_PER_FRAGMENT])
        selected = set(sorted({name for names in per_fragment.values() for name in names})[
            :SchemaManager._LEXICAL_TOP_K
        ])
        logger.debug(
            "词面命中通道完成",
            fragment_count=len(fragments),
            hit_fragment_count=len(per_fragment),
            selected=len(selected),
        )
        return selected

    @staticmethod
    def _build_fk_graph(tables: list) -> dict[str, set[str]]:
        """构建 FK 双向邻接表 {table_name: {related_table_names}}。

        同时建立出边（我引用谁）和入边（谁引用我），
        确保 JOIN 查询的上下游表都被覆盖。
        """
        graph: dict[str, set[str]] = {}
        for t in tables:
            graph.setdefault(t.name.lower(), set())
            for r in (t.relations or []):
                src = t.name.lower()
                dst = r.target_table.lower()
                graph.setdefault(src, set()).add(dst)
                graph.setdefault(dst, set()).add(src)
        return graph

    @staticmethod
    def _expand_fk_neighbors(
        seed_tables: set[str], fk_graph: dict[str, set[str]]
    ) -> set[str]:
        """将种子表集合按 FK 图扩张 1-hop。"""
        result = set(seed_tables)
        for t in seed_tables:
            neighbors = fk_graph.get(t.lower(), set())
            result.update(neighbors)
        return result

    # ── 结构化混合筛选（spec/62 §5，hybrid 模式） ─────────

    # 方法作用：把授权快照的表与列构建为 BM25/Exact 语料文档。
    # Args: tables - 授权快照表列表；datasource_name - 数据源；effective_tenant_id - 生效租户；
    #       snapshot_version - 可选快照版本（有版本/时间戳来源时携带，无则空串）。
    # Returns: IndexedDocument 列表（metadata 携带与 Dense 通道一致的过滤条件）。
    # 说明: metadata.document_version 仅辅助 BM25 语料指纹失效；Schema 文档
    #       的内容哈希（字段名/注释/关系文本）才是指纹主判据——表字段改名
    #       等纯内容变化即使版本不变也会触发索引重建。
    @staticmethod
    def _schema_corpus_docs(
        tables: list,
        datasource_name: str,
        effective_tenant_id: int,
        snapshot_version: str = "",
    ) -> list:
        from src.knowledge.bm25_retriever import IndexedDocument, IndexedField

        docs: list[IndexedDocument] = []
        metadata = {
            "category": "table",
            "datasource": datasource_name,
            "visibility": "tenant",
            "tenant_id": effective_tenant_id,
            "document_version": str(snapshot_version or ""),
        }
        for table in tables:
            name = str(getattr(table, "name", "") or "").strip()
            if not name:
                continue
            description = str(getattr(table, "description", "") or "")
            columns = list(getattr(table, "columns", []) or [])
            column_texts: list[str] = []
            comment_texts: list[str] = []
            exact_keys: list[str] = [f"table:{name}"]
            for column in columns:
                col_name = str(getattr(column, "name", "") or "").strip()
                if not col_name:
                    continue
                col_comment = str(getattr(column, "comment", "") or "")
                column_texts.append(col_name)
                if col_comment:
                    comment_texts.append(f"{col_name} {col_comment}")
                exact_keys.append(f"column:{col_name}")
                exact_keys.append(f"tablecolumn:{name}.{col_name}")
            relations = list(getattr(table, "relations", []) or [])
            relation_text = " ".join(
                f"{rel.target_table}.{rel.join_key}"
                + (f"={rel.target_column}" if getattr(rel, "target_column", "") else "")
                for rel in relations
            )
            content = " ".join(
                part for part in (description, " ".join(comment_texts), relation_text) if part
            )
            fields: list[IndexedField] = [
                IndexedField(name="table_name", text=name, weight=3.0),
                IndexedField(name="content", text=content, weight=1.2),
            ]
            if column_texts:
                fields.append(
                    IndexedField(name="column_name", text=" ".join(column_texts), weight=2.5)
                )
            docs.append(
                IndexedDocument(
                    doc_id=f"table:{datasource_name}.{name}",
                    resource_type="table",
                    title=name,
                    content=content,
                    metadata=dict(metadata),
                    fields=fields,
                    exact_keys=exact_keys,
                )
            )
        return docs

    # 方法作用：结构化混合筛选——多通道召回 + RRF + Schema Graph 多跳补全（+ 重排）。
    # Args: self - SchemaManager 实例；snapshot - 完整快照；user_query - 用户问题；
    #       datasource_name - 数据源；mode - 逻辑模式；tenant_id - 可选显式租户。
    # Returns: (筛选后快照, JOIN 路径列表)。
    # Raises: 异常向上传播，由调用方决定回退 baseline 管线。
    async def _hybrid_filter_tables(
        self,
        snapshot,
        user_query: str,
        datasource_name: str,
        mode: str,
        *,
        tenant_id: int | None = None,
    ):
        from src.config import get_settings
        from src.knowledge.hybrid_retriever import HybridCorpus
        from src.knowledge.retrieval import _build_dense_embedder, _get_hybrid_runtime
        from src.knowledge.retrieval_contracts import RetrievalQuery
        from src.knowledge.schema_graph import SchemaGraph

        tables = list(snapshot.tables or [])
        effective_tenant_id = (
            self._current_tenant_id() if tenant_id is None else int(tenant_id)
        )
        settings = get_settings()
        retriever, config = _get_hybrid_runtime(settings)
        docs = self._schema_corpus_docs(
            tables,
            datasource_name,
            effective_tenant_id,
            # 快照对象未来若携带版本/生成时间则自动纳入语料指纹；当前
            # SchemaSnapshot 无版本字段，空串由内容哈希兜底失效。
            snapshot_version=str(getattr(snapshot, "version", "") or ""),
        )
        filter_group = {
            "category": "table",
            "datasource": datasource_name,
            "visibility": "tenant",
            "tenant_id": effective_tenant_id,
        }

        async def corpus_provider(_filters: dict[str, Any]) -> list[Any]:
            return docs

        async def dense_search(
            filters: dict[str, Any], dense_top_k: int, query_vector: list[float] | None
        ) -> list[Any]:
            from src.memory.vector_store import get_vector_store

            store = await get_vector_store()
            try:
                return await store.search(
                    user_query,
                    top_k=min(max(dense_top_k, 1), 50),
                    filters=filters,
                    query_vector=query_vector,
                )
            except TypeError:
                return await store.search(
                    user_query, top_k=min(max(dense_top_k, 1), 50), filters=filters
                )

        # 表候选保留原始大小写；候选 title 从条目 id 前缀后段还原。
        prefix = self._scoped_entry_id("table", datasource_name, "", tenant_id=effective_tenant_id)

        async def dense_with_titles(
            filters: dict[str, Any], dense_top_k: int, query_vector: list[float] | None
        ) -> list[Any]:
            results = await dense_search(filters, dense_top_k, query_vector)
            normalized: list[Any] = []
            for result in results or []:
                result_id = str(getattr(result, "id", "") or "")
                title = result_id[len(prefix):] if prefix and result_id.startswith(prefix) else result_id
                normalized.append(
                    type(
                        "DenseTableResult",
                        (),
                        {
                            "id": f"table:{datasource_name}.{title}" if title else result_id,
                            "content": str(getattr(result, "content", "") or ""),
                            "metadata": dict(getattr(result, "metadata", {}) or {}) | {"table_name": title},
                            "score": float(getattr(result, "score", 0.0) or 0.0),
                        },
                    )()
                )
            return normalized

        corpus = HybridCorpus(
            corpus_provider=corpus_provider,
            dense_search=dense_with_titles,
            schema_graph=(
                SchemaGraph.build({table.name: table for table in tables})
                if mode in ("hybrid_rrf_graph", "hybrid_rrf_graph_rerank", "full")
                else None
            ),
            # 词面同义词通道（既有确定性兜底）作为图谱种子，弥补 BM25/语义通道的中文同义词缺口。
            extra_seed_tables=sorted(self._lexical_hit_tables(user_query, tables)),
        )
        # Dense 通道的请求级向量编码直接挂到真实向量存储。
        from src.memory.vector_store import get_vector_store as _get_store

        try:
            real_store = await _get_store()
            corpus.dense_embedder = _build_dense_embedder(real_store)
        except Exception as exc:
            logger.debug("Schema 混合筛选无法获取向量存储，Dense 通道走文本编码", error=type(exc).__name__)

        retrieval_query = RetrievalQuery(
            query=user_query,
            datasource=datasource_name,
            top_k=max(len(tables) // 2, 30),
            mode=mode,  # type: ignore[arg-type]
            filter_groups=[filter_group],
            tenant_id=effective_tenant_id,
        )
        result = await retriever.retrieve(retrieval_query, corpus)

        selected: set[str] = set()
        join_paths: list[Any] = []
        for candidate in result.candidates:
            if candidate.resource_type != "table":
                continue
            title = str(candidate.title or "").strip()
            if title:
                selected.add(title.lower())
            for path in candidate.join_paths:
                if path not in join_paths:
                    join_paths.append(path)
                for table in path.tables:
                    selected.add(str(table).lower())
        if not selected:
            # 全通道空命中（空库/极端查询）：与 baseline 语义搜索无结果的兜底一致，回退全量。
            logger.warning("混合 Schema 筛选空命中，回退全量快照", table_count=len(tables))
            return snapshot, []

        filtered_tables = [t for t in tables if str(t.name).lower() in selected]
        from src.datasource.schema_snapshot import SchemaSnapshot

        logger.debug(
            "混合 Schema 筛选完成",
            total=len(tables),
            selected=len(filtered_tables),
            join_paths=len(join_paths),
            graph_expanded=len(result.trace.graph_expanded_tables),
            channels=result.trace.channel_counts,
        )
        return SchemaSnapshot(tables=filtered_tables), join_paths

    # 方法作用：在当前数据源和租户知识分区中检索相关表名。
    # Args: self - SchemaManager 实例；user_query - 用户查询；datasource_name - 数据源名称；tables - 候选表；tenant_id - 可选显式租户 ID。
    # Returns: 相关表名集合。
    async def _semantic_search_tables(
        self,
        user_query: str,
        datasource_name: str,
        tables: list,
        *,
        tenant_id: int | None = None,
    ) -> set[str]:
        """通过向量语义搜索找到与用户查询最相关的表。"""
        logger.debug(
            "Schema 语义搜索入口",
            datasource=datasource_name,
            query=user_query[:60],
            table_count=len(tables),
        )
        try:
            from src.memory.vector_store import get_vector_store

            store = await get_vector_store()
            effective_tenant_id = (
                self._current_tenant_id() if tenant_id is None else int(tenant_id)
            )
            results = await store.search(
                user_query,
                top_k=50,
                filters={
                    "category": "table",
                    "datasource": datasource_name,
                    "visibility": "tenant",
                    # 无条件带租户：条目 metadata 的 tenant_id 由写入侧无条件写入，
                    # 读取侧必须对称，不能挂在 knowledge_isolation_enabled 上——
                    # 该开关等于 multi_tenant，其默认值是 False，一旦部署漏配，
                    # 同一向量库里多租户的表条目会互相可见。
                    "tenant_id": effective_tenant_id,
                },
            )
            if not results:
                logger.warning("语义搜索无结果，回退到全部表")
                return {t.name.lower() for t in tables}

            # 前缀必须与过滤条件用同一个租户：_scoped_entry_id 默认读
            # _current_tenant_id()，显式传 tenant_id 调用时会与 filters 里的
            # effective_tenant_id 不一致，导致已检索到的候选被整批丢弃（表现为筛出 0 张表）。
            prefix = self._scoped_entry_id(
                "table", datasource_name, "", tenant_id=effective_tenant_id,
            )
            matched: list[tuple[str, float]] = []
            for r in results:
                if r.id.startswith(prefix):
                    table_name = r.id[len(prefix):]
                    matched.append((table_name, 1.0 - r.score))

            # 按相似度排序，取 top-K
            matched.sort(key=lambda x: x[1])
            selected = {name for name, _ in matched[:self._SEMANTIC_TOP_K]}
            logger.debug("语义搜索匹配", query=user_query[:60],
                        candidates=len(matched), selected=len(selected))
            return selected
        except Exception as exc:
            logger.warning(
                "语义搜索失败，回退到全部表",
                error=str(exc),
                exc_info=True,
            )
            return {t.name.lower() for t in tables}

    # ── 格式化辅助 ─────────────────────────────────────

    def _format_table_summary(
        self, table_name: str, description: str, columns_desc: str
    ) -> str:
        """
        「orders - 订单表，包含字段: id(UInt64), amount(Float64), ...」
        """
        parts = [table_name]
        if description:
            parts.append(f" - {description}")
        if columns_desc:
            parts.append(f"，包含字段: {columns_desc}")
        return "".join(parts)

    def _format_column_detail(
        self, table_name: str, col_name: str, col_type: str, comment: str
    ) -> str:
        """「orders.amount: Float64 - 订单金额」"""
        base = f"{table_name}.{col_name}: {col_type}"
        if comment:
            base += f" - {comment}"
        return base

    async def close(self) -> None:
        """释放 SchemaManager 持有的数据源精确缓存资源。"""
        logger.debug("关闭 SchemaManager 入口")
        close_cache = getattr(self._datasource_cache, "close", None)
        if close_cache is not None:
            try:
                await close_cache()
            except Exception as exc:
                logger.error("关闭数据库内容缓存失败", error=str(exc), exc_info=True)
        logger.info("关闭 SchemaManager 完成")


# 方法作用：从当前 AppContext 获取 SchemaManager。
# Args: 无。
# Returns: 当前应用独享的 SchemaManager 实例。
def get_schema_manager() -> SchemaManager:
    """获取当前应用的 SchemaManager。"""
    from src.app_context import get_app_context

    logger.debug("获取 SchemaManager 入口")
    result = get_app_context().get_or_create(
        "schema_manager",
        SchemaManager,
        closer=SchemaManager.close,
    )
    logger.debug("获取 SchemaManager 完成")
    return result
