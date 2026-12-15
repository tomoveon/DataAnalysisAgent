"""Schema 关联图 — 基于 TableRelation 字段映射的有界多跳 JOIN 路径补全。

模块边界（对应 spec/62 §5）：
- 图只由调用方传入的已授权快照构建；本模块不做 ACL、不发起任何数据库访问。
  find_join_paths 只在传入 tables 的表集合内搜索，天然无越权可达。
- 同名推断（name_inference）边必须由调用方显式构造并以低 confidence 传入，
  本模块不做任何同名推断。
- 表名统一 casefold 建图，但 SchemaJoinEdge / SchemaJoinPath 输出保留原始大小写。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.datasource.schema_snapshot import TableRelation, TableSchema
from src.knowledge.retrieval_contracts import GraphConfig, SchemaJoinEdge, SchemaJoinPath
from src.logging_config import get_logger

logger = get_logger(__name__)

# 边证据来源优先级：同名推断 < 业务关系 < 真实外键；重复边去重时高优先级保留。
# 不在表内的 source 值一律按 name_inference（最低信任）处理，保证 SchemaJoinEdge
# 的 source 字面量契约不被未知取值破坏。
_SOURCE_PRIORITY: dict[str, int] = {
    "name_inference": 0,
    "business_relation": 1,
    "foreign_key": 2,
}


@dataclass(frozen=True)
class _GraphEdge:
    """图内的有向关联边（from 引用 to），保存原始大小写表名。

    source 在建边时已归一化为 JoinEdgeSource 合法字面量，confidence 已夹取到 [0, 1]。
    """

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    source: str
    confidence: float

    # 方法作用：转换为对外共享契约 SchemaJoinEdge。
    # Args: 无额外参数。
    # Returns: 契约边实例（字段一一对应）。
    def as_join_edge(self) -> SchemaJoinEdge:
        return SchemaJoinEdge(
            from_table=self.from_table,
            from_column=self.from_column,
            to_table=self.to_table,
            to_column=self.to_column,
            source=self.source,  # type: ignore[arg-type]  # 建边时已归一化为合法字面量
            confidence=self.confidence,
        )


@dataclass(frozen=True)
class _PairPath:
    """一对种子表之间的一条候选路径（内部中间结构）。"""

    tables: tuple[str, ...]
    edges: tuple[_GraphEdge, ...]
    score: float


# 方法作用：归一化调用方补充边（extra_relations）为 (来源表名, TableRelation) 序列。
# Args: extra_relations - 支持三种形态：
#       1) Mapping[来源表名, Sequence[TableRelation]]；
#       2) Sequence[(来源表名, TableRelation)] 二元组；
#       3) 其他元素（如裸 TableRelation）因缺少来源表名无法定位边，跳过并告警。
# Returns: (来源表名, TableRelation) 列表；不抛异常，非法元素仅记录告警并跳过。
def _iter_extra_relations(
    extra_relations: Mapping[str, Sequence[TableRelation]]
    | Sequence[TableRelation | tuple[str, TableRelation]]
    | None,
) -> list[tuple[str, TableRelation]]:
    if not extra_relations:
        return []
    pairs: list[tuple[str, TableRelation]] = []
    if isinstance(extra_relations, Mapping):
        for from_table, rels in extra_relations.items():
            for rel in (rels or ()):
                if isinstance(rel, TableRelation):
                    pairs.append((str(from_table or ""), rel))
                else:
                    logger.warning("extra_relations 元素类型不识别，已跳过", item_type=type(rel).__name__)
        return pairs
    for item in extra_relations:
        if isinstance(item, TableRelation):
            # 裸 TableRelation 只有 target_table 一侧，缺少来源表名，无法建边。
            logger.warning(
                "extra_relations 缺少来源表名（应为 (表名, TableRelation) 二元组），已跳过",
                target_table=item.target_table,
            )
            continue
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and isinstance(item[1], TableRelation)
        ):
            pairs.append((str(item[0] or ""), item[1]))
            continue
        logger.warning("extra_relations 元素类型不识别，已跳过", item_type=type(item).__name__)
    return pairs


class SchemaGraph:
    """Schema 关联图：节点=表（casefold 键），边=字段级关联（保留原始大小写）。

    通过 :meth:`build` 构造；本类只做纯内存图计算，不做权限校验——图本身
    由调用方从已授权快照构建，搜索永远不会越过传入表集合的边界。
    """

    def __init__(self) -> None:
        self._names: dict[str, str] = {}  # casefold 表名 → 原始表名
        self._edges: dict[tuple[str, str, str, str], _GraphEdge] = {}  # 去重后的边
        self._adj: dict[str, list[tuple[str, _GraphEdge]]] = {}  # casefold 表名 → (邻居, 边)
        self._skipped_edges: int = 0

    # ── 构建 ────────────────────────────────────────────

    # 方法作用：从已授权快照构建关联图，并合并调用方补充边（业务关系/同名推断）。
    # Args: tables - {表名(原始大小写): TableSchema}，来自 SchemaSnapshot.tables；
    #       extra_relations - 补充边，支持 Mapping[表名, relations] 或
    #       [(表名, TableRelation)] 二元组；name_inference 边必须已标低 confidence，
    #       本类不做同名推断。
    # Returns: 只含传入表集合的 SchemaGraph 实例。
    @classmethod
    def build(
        cls,
        tables: Mapping[str, TableSchema],
        extra_relations: Mapping[str, Sequence[TableRelation]]
        | Sequence[TableRelation | tuple[str, TableRelation]]
        | None = (),
    ) -> "SchemaGraph":
        graph = cls()
        # 先注册全部节点再建边：保证表在映射中的声明顺序不影响边是否可达。
        prepared: list[tuple[str, TableSchema]] = []
        for key, schema in tables.items():
            name = str(key or getattr(schema, "name", "") or "").strip()
            if not name:
                continue
            graph._register(name)
            prepared.append((name, schema))
        for name, schema in prepared:
            for rel in (schema.relations or []):
                graph._add_edge(name, rel)
        for from_table, rel in _iter_extra_relations(extra_relations):
            graph._add_edge(from_table, rel)
        graph._index()
        logger.info(
            "Schema 关联图构建完成",
            table_count=len(graph._names),
            edge_count=len(graph._edges),
            skipped_edge_count=graph._skipped_edges,
        )
        return graph

    # 方法作用：注册图节点（casefold 键，保留首个原始大小写写法）。
    # Args: name - 原始表名。
    # Returns: casefold 后的图内键。
    def _register(self, name: str) -> str:
        cf = name.casefold()
        if cf and cf not in self._names:
            self._names[cf] = name
        return cf

    # 方法作用：添加一条关联边，两端必须都在传入快照内（授权边界，越界即不建图）。
    # Args: from_table - 来源表名（原始大小写）；rel - 该表声明的关联关系。
    # Returns: 无返回值；越界/缺端/非法来源的边只计入跳过数。
    def _add_edge(self, from_table: str, rel: TableRelation) -> None:
        from_name = str(from_table or "").strip()
        target_name = str(rel.target_table or "").strip()
        if not from_name or not target_name:
            self._skipped_edges += 1
            return
        from_cf = from_name.casefold()
        target_cf = target_name.casefold()
        if from_cf not in self._names or target_cf not in self._names:
            # 关联目标不在传入快照内：图不收录该边，搜索因此天然无越权可达。
            self._skipped_edges += 1
            return
        source = rel.source if rel.source in _SOURCE_PRIORITY else "name_inference"
        if source != rel.source:
            logger.debug("关联边来源字面量不识别，按 name_inference 处理", source=str(rel.source))
        try:
            confidence = min(max(float(rel.confidence), 0.0), 1.0)
        except (TypeError, ValueError):
            confidence = 0.0
        edge = _GraphEdge(
            from_table=self._names[from_cf],
            from_column=str(rel.join_key or ""),
            to_table=self._names[target_cf],
            to_column=str(rel.target_column or ""),
            source=source,
            confidence=confidence,
        )
        # 去重键：两端表 + 两端列（均 casefold）。同一对列的重复关系只保留
        # 证据更强的一条（来源优先级高者优先，其次 confidence 高者）。
        key = (from_cf, target_cf, edge.from_column.casefold(), edge.to_column.casefold())
        existing = self._edges.get(key)
        if existing is None or (
            _SOURCE_PRIORITY[edge.source], edge.confidence
        ) > (_SOURCE_PRIORITY[existing.source], existing.confidence):
            self._edges[key] = edge

    # 方法作用：把去重后的边编译为双向邻接表（JOIN 场景出边入边都可走）。
    # Args: 无额外参数。
    # Returns: 无返回值；自环边只保留出边方向一次，防止邻接重复。
    def _index(self) -> None:
        adj: dict[str, list[tuple[str, _GraphEdge]]] = {}
        for (from_cf, to_cf, _fc, _tc), edge in self._edges.items():
            adj.setdefault(from_cf, []).append((to_cf, edge))
            if from_cf != to_cf:
                adj.setdefault(to_cf, []).append((from_cf, edge))
        self._adj = adj

    # ── 查询 ────────────────────────────────────────────

    # 方法作用：返回与指定表直接相连的邻居表（出边+入边，原始大小写，稳定排序）。
    # Args: table - 表名（任意大小写）。
    # Returns: 邻居表名列表（按 casefold 字典序）；未知表返回空列表。
    def neighbors(self, table: str) -> list[str]:
        cf = str(table or "").strip().casefold()
        found: set[str] = set()
        for nbr_cf, _edge in self._adj.get(cf, ()):
            found.add(self._names.get(nbr_cf, nbr_cf))
        return sorted(found, key=str.casefold)

    # 方法作用：单边有效权重 = confidence ×（name_inference 边再乘低置信惩罚系数）。
    # Args: edge - 图内边；penalty - GraphConfig.name_inference_penalty。
    # Returns: 非负权重。
    @staticmethod
    def _edge_weight(edge: _GraphEdge, penalty: float) -> float:
        weight = edge.confidence
        if edge.source == "name_inference":
            weight *= penalty
        return weight

    # 方法作用：两表之间有界 BFS 最短路径枚举（同层等长候选全部保留，按部分得分截断）。
    # Args: src_cf / dst_cf - 起点/终点 casefold 键（都必须在图内）；
    #       max_hops - 跳数上限；max_paths - 每节点/每对候选数上限；
    #       penalty - name_inference 惩罚系数。
    # Returns: (tables 元组, edges 元组) 列表（最多 max_paths 条）；不可达返回空列表。
    def _shortest_paths(
        self,
        src_cf: str,
        dst_cf: str,
        max_hops: int,
        max_paths: int,
        penalty: float,
    ) -> list[tuple[tuple[str, ...], tuple[_GraphEdge, ...]]]:
        if src_cf not in self._names or dst_cf not in self._names or src_cf == dst_cf:
            return []
        # visited 记录节点首次发现层级：BFS 访问集合防环，路径不含重复表。
        visited: dict[str, int] = {src_cf: 0}
        # frontier: 节点 → 该节点当前最短路径候选 [(tables, edges, 置信度乘积)]
        frontier: dict[str, list[tuple[tuple[str, ...], tuple[_GraphEdge, ...], float]]] = {
            src_cf: [((self._names[src_cf],), (), 1.0)],
        }
        for depth in range(1, max_hops + 1):
            next_frontier: dict[str, list[tuple[tuple[str, ...], tuple[_GraphEdge, ...], float]]] = {}
            for node_cf, entries in frontier.items():
                for nbr_cf, edge in self._adj.get(node_cf, ()):
                    if nbr_cf in visited:
                        continue
                    bucket = next_frontier.setdefault(nbr_cf, [])
                    weight = self._edge_weight(edge, penalty)
                    for tables, edges, product in entries:
                        bucket.append(
                            (
                                tables + (self._names[nbr_cf],),
                                edges + (edge,),
                                product * weight,
                            )
                        )
            if not next_frontier:
                break
            for nbr_cf, bucket in next_frontier.items():
                visited[nbr_cf] = depth
                # 每节点候选有界（防组合爆炸）：同层同跳数只比置信度乘积，
                # 同分按表名元组字典序稳定截断。
                if len(bucket) > max_paths:
                    bucket.sort(key=lambda item: (-item[2], item[0]))
                    del bucket[max_paths:]
            if dst_cf in next_frontier:
                return [(tables, edges) for tables, edges, _ in next_frontier[dst_cf]]
            frontier = next_frontier
        return []

    # 方法作用：计算路径得分 = Π边(置信度×惩罚) / 跳数 + 路径触及种子的 relevant 均值。
    # Args: tables - 路径表序列；edges - 路径边序列；config - 图补全参数；
    #       seed_scores - casefold 种子名 → 相关性分。
    # Returns: 路径得分（无种子分时为纯结构得分）。
    def _score_path(
        self,
        tables: tuple[str, ...],
        edges: tuple[_GraphEdge, ...],
        config: GraphConfig,
        seed_scores: Mapping[str, float],
    ) -> float:
        base = 1.0
        for edge in edges:
            base *= self._edge_weight(edge, config.name_inference_penalty)
        base /= max(len(tables) - 1, 1)
        touched = [
            seed_scores[cf]
            for cf in (t.casefold() for t in tables)
            if cf in seed_scores
        ]
        mean_relevant = sum(touched) / len(touched) if touched else 0.0
        return base + mean_relevant

    # 方法作用：给定初始召回的种子表，返回把它们连成整体的关联路径 + 孤立种子的补全缺口路径。
    # Args: seed_tables - 种子表名（任意大小写，自动去重）；config - 图补全参数；
    #       relevant_score - 种子表相关性（RRF 分），参与路径排序。
    # Returns: SchemaJoinPath 列表。完整路径按得分降序（同分按 tables 元组字典序）；
    #          无法连接的种子生成 incomplete=True + missing_tables 的缺口路径，不静默丢弃。
    def find_join_paths(
        self,
        seed_tables: Sequence[str],
        config: GraphConfig | None = None,
        relevant_score: Mapping[str, float] | None = None,
    ) -> list[SchemaJoinPath]:
        config = config or GraphConfig()
        # 1. 种子规范化：casefold 去重；图内表使用快照原始大小写，图外种子保留传入写法。
        seeds: list[str] = []
        seen_cf: set[str] = set()
        for raw in seed_tables or ():
            name = str(raw or "").strip()
            cf = name.casefold()
            if not name or cf in seen_cf:
                continue
            seen_cf.add(cf)
            seeds.append(self._names.get(cf, name))
        if len(seeds) <= 1:
            return []
        seed_name_by_cf = {s.casefold(): s for s in seeds}
        ordered = sorted(seeds, key=str.casefold)
        seed_scores: dict[str, float] = {}
        for key, value in (relevant_score or {}).items():
            try:
                seed_scores[str(key or "").casefold()] = float(value or 0.0)
            except (TypeError, ValueError):
                seed_scores[str(key or "").casefold()] = 0.0

        # 2. 种子两两求有界最短路径候选（每对最多 max_paths_per_pair 条）。
        pair_candidates: list[_PairPath] = []
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                for tables, edges in self._shortest_paths(
                    ordered[i].casefold(),
                    ordered[j].casefold(),
                    config.max_hops,
                    config.max_paths_per_pair,
                    config.name_inference_penalty,
                ):
                    pair_candidates.append(
                        _PairPath(
                            tables=tables,
                            edges=edges,
                            score=self._score_path(tables, edges, config, seed_scores),
                        )
                    )

        # 3. 全局按得分贪心保留路径；扩展引入的新表总数受 max_expanded_tables 约束
        #    （得分高者优先保留；被放弃的路径对应的种子在下一步转为显式缺口）。
        pair_candidates.sort(key=lambda c: (-c.score, c.tables))
        seed_cfs = {s.casefold() for s in ordered}
        expanded_cfs: set[str] = set()
        kept: list[_PairPath] = []
        for candidate in pair_candidates:
            new_cfs = {t.casefold() for t in candidate.tables} - seed_cfs - expanded_cfs
            if len(expanded_cfs) + len(new_cfs) > config.max_expanded_tables:
                continue
            expanded_cfs.update(new_cfs)
            kept.append(candidate)

        # 4. 并查集求种子连通性；未连入主分量的种子生成 incomplete 缺口路径。
        parent: dict[str, str] = {cf: cf for cf in seed_cfs}

        # 方法作用：并查集查找（路径压缩，迭代实现防深递归）。
        def _find(node: str) -> str:
            root = node
            while parent[root] != root:
                root = parent[root]
            while parent[node] != root:
                parent[node], node = root, parent[node]
            return root

        def _union(a: str, b: str) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                # 统一挂到字典序小的根上，保证分量代表确定性。
                if ra <= rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        for candidate in kept:
            _union(candidate.tables[0].casefold(), candidate.tables[-1].casefold())
        components: dict[str, list[str]] = {}
        for cf in seed_cfs:
            components.setdefault(_find(cf), []).append(cf)
        # 主分量：种子最多 > relevant 总分高 > 最小 casefold 种子字典序小。
        primary_cfs = min(
            components.values(),
            key=lambda group: (
                -len(group),
                -sum(seed_scores.get(cf, 0.0) for cf in group),
                min(group),
            ),
        )
        # 主分量代表表取字典序最小成员（与分量成员的收集顺序无关，保证确定性）。
        primary_cf = min(primary_cfs) if primary_cfs else ordered[0].casefold()
        primary_rep = self._names.get(primary_cf, seed_name_by_cf.get(primary_cf, ordered[0]))

        complete_paths: list[SchemaJoinPath] = []
        for candidate in kept:
            # 目标列缺失（旧数据只有 join_key 单列）的边让整条路径带缺口标记，
            # 下游必须显式标记 Prompt 缺口，禁止输出看似完整的 JOIN 上下文。
            has_missing_column = any(not edge.to_column for edge in candidate.edges)
            complete_paths.append(
                SchemaJoinPath(
                    tables=list(candidate.tables),
                    edges=[edge.as_join_edge() for edge in candidate.edges],
                    score=candidate.score,
                    incomplete=has_missing_column,
                    missing_tables=[],
                )
            )
        complete_paths.sort(key=lambda p: (-p.score, tuple(p.tables)))

        incomplete_paths: list[SchemaJoinPath] = []
        for cf in seed_cfs:
            if _find(cf) == _find(primary_cf):
                continue
            seed_name = seed_name_by_cf.get(cf, self._names.get(cf, cf))
            incomplete_paths.append(
                SchemaJoinPath(
                    tables=[primary_rep, seed_name],
                    edges=[],
                    score=0.0,
                    incomplete=True,
                    missing_tables=[seed_name],
                )
            )
        incomplete_paths.sort(key=lambda p: tuple(p.tables))

        logger.debug(
            "Schema 关联路径补全完成",
            seed_count=len(seeds),
            path_count=len(complete_paths),
            incomplete_path_count=len(incomplete_paths),
            expanded_table_count=len(expanded_cfs),
        )
        return complete_paths + incomplete_paths

    # 方法作用：返回路径保护所需的全部 (表, 列) 对（含边两端列），供 Prompt 裁剪保护使用。
    # Args: path - find_join_paths 输出的关联路径。
    # Returns: 按边顺序展开的 (表, 列) 列表；目标列缺失的残缺边无法保护具体列，跳过空列；
    #          同一 (表, 列) 重复出现只保留首次。
    @staticmethod
    def required_join_columns(path: SchemaJoinPath) -> list[tuple[str, str]]:
        result: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for edge in path.edges:
            ends = (
                (edge.from_table, edge.from_column),
                (edge.to_table, edge.to_column),
            )
            for table, column in ends:
                if not str(column or "").strip():
                    continue
                cf_key = (table.casefold(), column.casefold())
                if cf_key in seen:
                    continue
                seen.add(cf_key)
                result.append((table, column))
        return result
