"""结构化混合检索（Hybrid RAG）的共享数据契约。

所有检索通道（Dense / BM25 / Exact Match）、排名融合（RRF）、Schema 图谱
补全、重排与上下文组装都通过本模块的 Pydantic 模型交换数据，避免各模块
重复定义字段导致语义漂移。

设计约束（对应 spec/23 §3.3 蓝图）：
- 候选必须携带稳定资源标识（resource_id），融合去重不依赖正文哈希。
- 候选必须记录各通道排名/得分、RRF 得分、重排得分与匹配原因，供评测归因。
- 所有候选必须携带可见性与租户边界字段，融合层不做任何权限放大。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# 支持的逻辑检索模式：baseline 保持原有实现不变，其余按流水线阶段逐级增强。
RetrievalMode = Literal[
    "baseline",
    "hybrid_rrf",
    "hybrid_rrf_graph",
    "hybrid_rrf_graph_rerank",
    "full",
]

# 候选资源类型：融合层按类型分组配额，防止 Schema 条目挤掉业务知识。
ResourceType = Literal[
    "table",
    "column",
    "knowledge",
    "metric",
    "enum",
    "few_shot",
]

# 检索通道标识。
RetrievalChannel = Literal["dense", "bm25", "exact"]

# 关联边证据来源：真实外键 > 业务关系 > 同名推断（同名推断必须标记低置信度）。
JoinEdgeSource = Literal["foreign_key", "business_relation", "name_inference"]


class RetrievalQuery(BaseModel):
    """一次结构化混合检索的查询与授权边界。

    filter_groups 复用 ``build_accessible_knowledge_filters`` 产出的
    VectorStore metadata 过滤字典列表，各通道必须逐组下推，禁止先全局
    召回再应用层过滤。
    """

    query: str
    datasource: str = ""
    category: str = ""
    asset_id: str = ""
    source: str = ""
    top_k: int = 10
    mode: RetrievalMode = "hybrid_rrf"
    tenant_id: int | None = None
    user_id: int | None = None
    user_role: str = ""
    owner_only: bool = False
    filter_groups: list[dict[str, Any]] = Field(default_factory=list)
    # 请求级追踪标识，用于日志与评测对齐，不参与检索语义。
    trace_id: str = ""


class RetrievalCandidate(BaseModel):
    """多通道召回后的统一候选记录。

    channel_ranks / channel_scores 的键是通道名（dense/bm25/exact），
    rank 从 1 开始；未命中的通道不写键。scores 保存归一化原始得分，
    rrf_score / rerank_score 保存融合与重排后的得分。
    """

    resource_id: str
    resource_type: ResourceType
    title: str = ""
    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    channel_ranks: dict[str, int] = Field(default_factory=dict)
    channel_scores: dict[str, float] = Field(default_factory=dict)
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    match_reasons: list[str] = Field(default_factory=list)
    # 权限与版本边界：来自来源系统，融合与组装层只读不改。
    visibility: str = ""
    tenant_id: int | None = None
    owner_user_id: int | None = None
    version: str = ""
    locator: dict[str, Any] = Field(default_factory=dict)
    # Schema 图谱补全输出的关联路径（仅 table 类型候选可能携带）。
    join_paths: list["SchemaJoinPath"] = Field(default_factory=list)

    def is_authorized_in(self, filter_groups: list[dict[str, Any]]) -> bool:
        """复核候选是否落在任一授权过滤组内（应用层最终防线）。"""
        for filters in filter_groups:
            if self._matches_filters(filters):
                return True
        return False

    def _matches_filters(self, filters: dict[str, Any]) -> bool:
        for key, expected in filters.items():
            actual: Any = self.metadata.get(key, "")
            if key == "visibility":
                actual = self.visibility
            elif key == "tenant_id":
                actual = self.tenant_id
            elif key == "owner_user_id":
                actual = self.owner_user_id
            if isinstance(expected, str) and expected.startswith("not:"):
                if str(actual) == expected[4:]:
                    return False
                continue
            if str(actual) != str(expected):
                return False
        return True


class SchemaJoinEdge(BaseModel):
    """Schema 关联图中的一条有向边（from 引用 to）。"""

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    source: JoinEdgeSource = "foreign_key"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class SchemaJoinPath(BaseModel):
    """补全出的多跳关联路径。

    tables 按路径顺序排列；edges[i] 连接 tables[i] 与 tables[i+1]。
    incomplete 为 True 时表示预算或图约束导致路径信息不完整，
    下游必须显式标记缺口，禁止输出看似完整实则残缺的 JOIN 上下文。
    """

    tables: list[str]
    edges: list[SchemaJoinEdge] = Field(default_factory=list)
    score: float = 0.0
    incomplete: bool = False
    missing_tables: list[str] = Field(default_factory=list)

    @property
    def hops(self) -> int:
        return max(len(self.tables) - 1, 0)


class RetrievalTrace(BaseModel):
    """一次检索的完整追踪信息，供评测、日志与消融实验使用。

    日志红线：本结构不得携带查询正文、知识正文或完整 SQL，
    只记录计数、耗时与资源 ID。
    """

    mode: RetrievalMode = "hybrid_rrf"
    channel_counts: dict[str, int] = Field(default_factory=dict)
    channel_latencies_ms: dict[str, float] = Field(default_factory=dict)
    fused_candidate_count: int = 0
    graph_path_count: int = 0
    graph_expanded_tables: list[str] = Field(default_factory=list)
    rerank_method: str = ""
    rerank_candidate_count: int = 0
    embedding_stats: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """混合检索的最终输出：分类型候选 + 追踪。"""

    query: str = ""
    mode: RetrievalMode = "hybrid_rrf"
    candidates: list[RetrievalCandidate] = Field(default_factory=list)
    trace: RetrievalTrace = Field(default_factory=RetrievalTrace)

    def by_type(self, resource_type: ResourceType) -> list[RetrievalCandidate]:
        """按资源类型取候选，保持最终得分排序。"""
        return [item for item in self.candidates if item.resource_type == resource_type]


class RrfFusionConfig(BaseModel):
    """RRF 融合参数。"""

    k: int = Field(default=60, ge=1)
    weights: dict[str, float] = Field(
        default_factory=lambda: {"dense": 1.0, "bm25": 1.0, "exact": 1.2}
    )
    top_k: int = Field(default=50, ge=1, le=200)


class Bm25Config(BaseModel):
    """BM25 通道参数。"""

    k1: float = Field(default=1.5, ge=0.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    top_k: int = Field(default=20, ge=1, le=200)
    max_docs: int = Field(default=20000, ge=1)


class ExactMatchConfig(BaseModel):
    """精确匹配通道参数。"""

    top_k: int = Field(default=15, ge=1, le=100)


class GraphConfig(BaseModel):
    """Schema 图谱补全参数。"""

    max_hops: int = Field(default=3, ge=1, le=5)
    max_paths_per_pair: int = Field(default=3, ge=1, le=10)
    max_expanded_tables: int = Field(default=8, ge=1, le=30)
    # 低置信度（同名推断）边的路径得分乘数。
    name_inference_penalty: float = Field(default=0.4, ge=0.0, le=1.0)


class RerankerConfig(BaseModel):
    """重排参数：type 为 lightweight 时使用确定性规则重排。"""

    type: Literal["lightweight", "cross_encoder"] = "lightweight"
    model_path: str = ""
    top_n: int = Field(default=20, ge=1, le=100)
    timeout_seconds: float = Field(default=5.0, ge=0.5)
    batch_size: int = Field(default=16, ge=1, le=128)


class FewShotConfig(BaseModel):
    """动态 Few-shot 历史示例参数。"""

    max_examples: int = Field(default=3, ge=0, le=5)
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    # 结构重复去重的 AST 归一化签名阈值。
    dedup_structure_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class ContextBudgetConfig(BaseModel):
    """分类型上下文配额（字符），按优先级 P0/P1/P2 分配。"""

    schema_chars: int = Field(default=60000, ge=1000)
    grounding_chars: int = Field(default=10000, ge=500)
    few_shot_chars: int = Field(default=3000, ge=0)
    enum_chars: int = Field(default=2500, ge=0)


class RetrievalConfig(BaseModel):
    """混合检索总配置，可从应用配置反序列化。"""

    mode: RetrievalMode = "hybrid_rrf"
    dense_top_k: int = Field(default=20, ge=1, le=200)
    rrf: RrfFusionConfig = Field(default_factory=RrfFusionConfig)
    bm25: Bm25Config = Field(default_factory=Bm25Config)
    exact: ExactMatchConfig = Field(default_factory=ExactMatchConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    few_shot: FewShotConfig = Field(default_factory=FewShotConfig)
    context_budget: ContextBudgetConfig = Field(default_factory=ContextBudgetConfig)
    # 异构候选分组配额：table 类候选最多占比，防止挤掉知识/指标。
    type_quota: dict[str, float] = Field(
        default_factory=lambda: {"table": 0.4, "knowledge": 0.4, "metric": 0.15, "few_shot": 0.15}
    )


class ContextDroppedItem(BaseModel):
    """上下文组装阶段被裁剪的候选及原因。"""

    resource_id: str
    resource_type: ResourceType
    priority: Literal["P0", "P1", "P2"] = "P2"
    reason: str = ""


class ContextSelectionResult(BaseModel):
    """Token 预算内完成分类型上下文选择的结果。

    selected 按优先级顺序给出保留候选；dropped 给出被移除的完整候选
    及原因；estimated_chars 用于与动态 Prompt 预算对账。
    """

    selected: list[RetrievalCandidate] = Field(default_factory=list)
    dropped: list[ContextDroppedItem] = Field(default_factory=list)
    estimated_chars: int = 0
    enum_dictionary: dict[str, list[str]] = Field(default_factory=dict)
    few_shot_examples: list[dict[str, Any]] = Field(default_factory=list)
    protected_tables: list[str] = Field(default_factory=list)


RetrievalCandidate.model_rebuild()
