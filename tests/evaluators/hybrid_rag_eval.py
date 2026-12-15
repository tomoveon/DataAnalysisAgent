"""Hybrid RAG 检索消融评测运行器。

离线、确定性、可重复：同一语料 + 同一查询集 + 确定性 Fake Embedding，
对 baseline / dense_only / bm25_only / hybrid_rrf / +graph / +rerank / full
七种模式做逐步消融对照，输出脱敏 JSON 报告与 Markdown 摘要表。

模式与通道矩阵（通道开关见 ``MODE_CHANNEL_CONFIG``）：
- baseline：零复刻，直接调用真实 ``src.knowledge.retrieval.search_knowledge`` baseline
  分支（评测 AppContext 固定 retrieval_mode="baseline" + 关闭 Embedding 复用，
  案例身份经 use_identity_context 绑定），真实代码完整执行召回 + 过滤 +
  线性融合 + rerank_evidence 重排 + 截断；与真实实现的等价性由
  ``tests/test_evaluators.py::TestBaselineEquivalence`` 原始顺序对拍验证，
  报告 metadata 的 baseline_equivalence 段记录回归护栏指标。
  等价性边界：本 baseline 等价性证明范围 = 知识检索阶段；Schema 筛选阶段
  （SchemaManager ≤30 表全量 / 语义搜索+词面+一跳 FK）的 baseline 行为未纳入本对拍
  （大规模变体的 Schema 筛选阶段使用真实 SchemaManager._filter_relevant_tables，
  见 compute_large_corpus_metrics）。禁止声称完整生产系统等价。
- dense_only：channels={"dense"}，无 RRF（按 dense 分数直接排序），无 BM25/Exact 调用。
- bm25_only：channels={"bm25"}，无 RRF（按 BM25 分数直接排序），Dense 与 Embedding
  调用次数必须为 0，无 Exact。
- hybrid_rrf：channels={"dense","bm25","exact"} + 真实 ``rank_fusion.rrf_fuse`` 融合。
- hybrid_rrf_graph / hybrid_rrf_graph_rerank / full：同 hybrid_rrf，逐级启用
  真实 ``SchemaGraph`` 多跳补全 / 真实 ``LightweightCandidateReranker`` 重排 /
  真实 ``FewShotRetriever`` 动态 Few-shot + 真实 ``ContextAssembler`` 上下文组装。

模块接线（无静默回退）：BM25 / Exact / RRF / SchemaGraph / ContextAssembler /
FewShotRetriever / Reranker / select_prompt_tables / search_knowledge（baseline 直调）/
SchemaManager._filter_relevant_tables（大规模变体 Schema 筛选）全部直接使用 src/ 真实实现，
模块导入或调用失败会让对应模式显式失败（mode_skipped + 原因），评测工具必须跑真实实现。
运行器只保留以下本地装置（均属测试装置，无业务逻辑复刻）：
DatasetCorpus（语料 → IndexedDocument 数据准备）、DeterministicVectorStore（确定性向量库）、
DatasetMemoryStoreStub（Few-shot 记忆库最小替身）、build_schema_snapshot /
build_schema_vector_store（Schema 筛选阶段的快照与向量库替身）、
build_instrumented_schema_manager（SchemaManager 只读调用探针）、
_patched_production_vector_store（生产 get_vector_store 入口临时指向评测库）。

与真实业务编排的已知差异（报告固定披露）：
- 图谱补全种子只用融合表候选（resource_id），真实业务还会叠加词面通道种子
  （``_TABLE_LEXICAL_HINTS`` 词典），评测层不引入业务词典；
- 重排 ``top_n`` 取候选总数（真实业务默认 ``RerankerConfig.top_n=20`` 截断）；
- RRF ``top_k`` 取融合候选总数（真实业务默认 50）；
- 未启用 ``apply_type_quota`` 类型配额（真实 HybridRetriever 在融合与重排后启用）；
- 重排与融合候选集不截断，指标基于完整候选集合（阶段二另行评估最终注入集合）。

统计口径（跨实验组隔离）：
- 每个实验组独立 ``EmbeddingStats`` 与查询向量缓存；每个案例独立请求作用域；
  ``doc_encode_calls``（文档预编码）属语料准备，跨组共享，与查询编码分开统计；
- 嵌入计数四口径：doc_encode_calls / query_encode_calls / request_reuse_hits /
  cross_request_cache_hits（评测中恒 0，业务中存在）；
- 冷启动与预热分离：每组第一个案例记 cold_start_latency_ms，其余记 warm P50/P95；
- ``--shuffle-seed`` 随机化实验组执行顺序，验证检索指标与执行顺序无关。

安全红线：
- 三类授权范围（system / tenant / private）经真实 ``build_accessible_knowledge_filters``
  逐过滤组下推，越权召回率必须为 0；
- 日志与 stdout 摘要只输出 case_id / 计数 / 指标，不携带查询正文、知识正文或完整 SQL；
  JSON 报告中的逐案例明细同样只含 case_id 与指标（数据集本身为脱敏合成数据）。

用法：
    python -m tests.evaluators.hybrid_rag_eval --dataset tests/evaluators/rag_dataset.json \\
        --modes baseline,dense_only --k 10 --output docs/eval/hybrid_rag_report.json [--quick] \\
        [--shuffle-seed 42] [--large-corpus]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

# 真实业务模块（硬导入，无静默回退——评测工具必须跑真实实现）。
from src.datasource.schema_snapshot import TableRelation, TableSchema
from src.knowledge import bm25_retriever as _bm25_retriever
from src.knowledge import context_assembler as _context_assembler
from src.knowledge import exact_retriever as _exact_retriever
from src.knowledge import few_shot_retriever as _few_shot_retriever
from src.knowledge import rank_fusion as _rank_fusion
from src.knowledge import reranker as _reranker
from src.knowledge import schema_graph as _schema_graph
from src.knowledge.retrieval_contracts import (
    ContextBudgetConfig,
    FewShotConfig,
    GraphConfig,
    RetrievalCandidate,
    ResourceType,
    RrfFusionConfig,
)
from src.knowledge.retrieval_eval import (
    HybridRetrievalReport,
    compute_latency_percentiles,
    evaluate_hybrid_cases,
    evaluate_table_recall,
    ndcg_at_k,
)
from src.knowledge.tokenizer import tokenize
from src.logging_config import get_logger
from src.memory.vector_store import (
    NormalizedMetadataFilter,
    VectorEntry,
    VectorSearchResult,
    normalize_metadata_filters,
)

logger = get_logger(__name__)

# 真实 Bm25Retriever / ExactRetriever / IndexedDocument 语料契约（硬导入）。
IndexedDocument = _bm25_retriever.IndexedDocument
IndexedField = _bm25_retriever.IndexedField

DEFAULT_DATASET = "tests/evaluators/rag_dataset.json"
DEFAULT_TUNING_DATASET = "tests/evaluators/rag_dataset_tuning.json"
DEFAULT_MODES = "baseline,dense_only"
DEFAULT_OUTPUT = "docs/eval/hybrid_rag_report.json"

# 支持的消融模式（A~G 组对照）。
SUPPORTED_MODES: tuple[str, ...] = (
    "baseline",
    "dense_only",
    "bm25_only",
    "hybrid_rrf",
    "hybrid_rrf_graph",
    "hybrid_rrf_graph_rerank",
    "full",
)
# 依赖 BM25 通道的模式集合：通道初始化失败时标记 mode_skipped。
BM25_DEPENDENT_MODES = frozenset({"bm25_only", "hybrid_rrf", "hybrid_rrf_graph", "hybrid_rrf_graph_rerank", "full"})

# 评测数据集的 11 个类目（kebab-case，对应 spec/62 §9 标注维度）。
EVAL_CATEGORIES: tuple[str, ...] = (
    "zh-en-term-match",
    "exact-identifier-match",
    "synonym-alias",
    "multi-table-join",
    "ambiguous-column",
    "metric-caliber",
    "enum-value-match",
    "few-shot-template",
    "hard-negative",
    "tenant-privacy",
    "stale-knowledge",
)
DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")
# 评测集（≥60 条）的类目最小条数要求，防止标注漂移。
CATEGORY_MIN_COUNTS: dict[str, int] = {
    "zh-en-term-match": 12,
    "exact-identifier-match": 8,
    "synonym-alias": 6,
    "multi-table-join": 8,
    "ambiguous-column": 5,
    "metric-caliber": 6,
    "enum-value-match": 5,
    "few-shot-template": 6,
    "hard-negative": 4,
    "tenant-privacy": 6,
    "stale-knowledge": 3,
}

FAKE_EMBED_DIM = 64
# --quick 冒烟运行的案例上限。
QUICK_CASE_LIMIT = 20
# BM25 索引字段权重（spec/62 §4.1：表名 3.0、列名 2.5、注释 1.2、正文 1.0）。
BM25_FIELD_WEIGHTS = {"table_name": 3.0, "column_name": 2.5, "comment": 1.2, "content": 1.0}
# baseline 等价性对拍深度（独立于主评测 --k：与真实 search_knowledge 同参对拍，回归护栏）。
BASELINE_EQUIVALENCE_TOP_K = 20
# RRF 融合参数（spec/62 §4.4，与真实 RrfFusionConfig 默认一致）。
RRF_K = 60
RRF_WEIGHTS = {"dense": 1.0, "bm25": 1.0, "exact": 1.2}
# Schema 图谱补全上限（spec/62 §5，与真实 GraphConfig 默认一致）。
GRAPH_MAX_HOPS = 3
GRAPH_MAX_PATHS_PER_PAIR = 3
GRAPH_MAX_EXPANDED_TABLES = 8
# 混合模式各通道检索深度（exact 默认 15 对齐 ExactMatchConfig）。
HYBRID_DENSE_TOP_K = 20
HYBRID_BM25_TOP_K = 20
HYBRID_EXACT_TOP_K = 15
# 阶段二真实筛选路径的 Schema 字符预算（与 generate_sql._PROMPT_SCHEMA_MAX_CHARS 一致）。
PROMPT_SCHEMA_MAX_CHARS = 60000
# 动态 Few-shot 每案例注入上限（与真实 FewShotConfig 默认一致）。
FEWSHOT_MAX_EXAMPLES = 3
# 大规模变体干扰表数量（每个数据源 ≥40 张、30 列/表：语料表 12/10 张 + 40 张干扰表
# = 52/50 张 > 30 表阈值，稳定触发真实 SchemaManager._filter_relevant_tables 筛选路径；
# 62+ 表全宇宙渲染远超 60000 预算）。干扰表命名中性（extra_table_* / extra_col_*），
# 与评测查询零词面关联，真实参与 BM25/Dense/Exact/RRF 与 Schema 筛选竞争。
LARGE_CORPUS_MISC_TABLES = 40
LARGE_CORPUS_MISC_COLUMNS = 30
# 评测请求使用的身份角色（非 super_admin，保证三组授权过滤完整下推）。
EVAL_USER_ROLE = "analyst"


class ChannelUnavailable(RuntimeError):
    """检索通道不可用（初始化失败或接口不匹配），对应模式将被显式跳过。"""


# ─────────────────────────── 确定性嵌入后端 ───────────────────────────


@dataclass
class EmbeddingStats:
    """嵌入调用统计（四口径分离）。

    doc_encode_calls：文档预编码（语料准备，跨实验组共享，与查询编码分开统计）；
    query_encode_calls：查询编码次数；
    request_reuse_hits：同一请求内同文本向量复用命中；
    cross_request_cache_hits：跨请求缓存命中（评测中恒 0：每案例独立请求作用域；
    业务中存在持久化嵌入缓存时该计数大于 0）；
    encode_time_ms：查询编码累计耗时。
    """

    doc_encode_calls: int = 0
    query_encode_calls: int = 0
    request_reuse_hits: int = 0
    cross_request_cache_hits: int = 0
    encode_time_ms: float = 0.0

    # 方法作用：输出统计快照字典。
    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_encode_calls": self.doc_encode_calls,
            "query_encode_calls": self.query_encode_calls,
            "request_reuse_hits": self.request_reuse_hits,
            "cross_request_cache_hits": self.cross_request_cache_hits,
            "encode_time_ms": round(self.encode_time_ms, 4),
        }

    # 方法作用：请求内复用率 = 复用命中 /（编码 + 复用）；无嵌入调用时返回 "N/A"，禁止虚假命中率。
    def reuse_rate(self) -> float | str:
        total = self.query_encode_calls + self.request_reuse_hits
        if total == 0:
            return "N/A"
        return round(self.request_reuse_hits / total, 4)


@dataclass
class RequestScope:
    """请求级作用域：查询向量缓存 + 所属实验组统计对象。

    每个案例开始前由运行器新建并绑定到向量库，请求结束即弃，
    保证跨案例、跨实验组零缓存共享（跨请求缓存命中在评测中恒为 0）。
    """

    query_cache: dict[str, list[float]] = field(default_factory=dict)
    stats: EmbeddingStats = field(default_factory=EmbeddingStats)


# 方法作用：基于 tokenizer token 的稳定哈希投影到 dim 维并 L2 归一。
# Args: text - 任意混合语言文本；dim - 投影维度。
# Returns: L2 归一化后的向量；纯确定性、无模型，跨进程结果一致（语义质量有限）。
def deterministic_embed(text: str, dim: int = FAKE_EMBED_DIM) -> list[float]:
    vector = [0.0] * dim
    for token, count in Counter(tokenize(str(text))).items():
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(value * value for value in vector))
    if norm > 0:
        vector = [value / norm for value in vector]
    return vector


class OnnxDenseEmbedder:
    """真实本地嵌入后端：复用项目生产同源的 src/memory/embedding_backend。

    硬性要求（spec/62 验收）：必须走完整 tokenizer → ONNX 前向 → mean pooling
    → L2 归一化管线，禁止用假 token id 驱动模型（语义无效的"真实推理"）。
    模型目录需符合项目约定（base/onnx/model.onnx + base/tokenizer.json）。
    任一前置条件不满足时保持禁用并在报告中如实标注 disable_reason，
    运行器回退 deterministic_embed 且 fake_embedding=true，绝不静默伪装。
    """

    # 方法作用：初始化真实嵌入后端（生产同源 load_embed_fn）。
    # Args: model_path - sentence-transformers 导出的模型目录。
    # Returns: 无返回值。
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.enabled = False
        self.disable_reason = ""
        self.model_name = ""
        self.vector_dim = 0
        self.inference_backend = ""
        self._encode_fn: Any = None
        if not model_path:
            self.disable_reason = "未提供 --real-embedding 路径"
            return
        if not Path(model_path).exists():
            self.disable_reason = f"模型路径不存在：跳过真实嵌入（{model_path}）"
            return
        try:
            from src.memory.embedding_backend import load_embed_fn
        except ImportError as exc:
            self.disable_reason = f"embedding_backend 导入失败：跳过真实嵌入（{exc}）"
            return
        try:
            self._encode_fn = load_embed_fn(model_path)
            probe = self._encode_fn(["嵌入维度探测 probe"])
            if not probe or not probe[0]:
                raise RuntimeError("模型输出为空")
            self.vector_dim = len(probe[0])
            self.enabled = True
            self.model_name = Path(model_path).name
            self.inference_backend = "onnxruntime CPU (生产同源 embedding_backend.load_embed_fn)"
        except Exception as exc:  # noqa: BLE001 - 模型不可用时如实禁用，不回退伪装
            self._encode_fn = None
            self.disable_reason = f"真实模型加载/探测失败：跳过真实嵌入（{type(exc).__name__}: {exc}）"

    # 方法作用：探测嵌入维度（已在本构造中用真实 tokenizer 管线探测）。
    # Returns: 维度数；未启用时返回 0。
    def probe_dim(self) -> int:
        return self.vector_dim if self.enabled else 0

    # 方法作用：用生产同源管线编码文本（真实 tokenizer + ONNX 前向 + mean pooling）。
    # Args: text - 待编码文本。
    # Returns: L2 归一化向量。
    # Raises: RuntimeError - 未启用时调用。
    def encode(self, text: str) -> list[float]:
        if not self.enabled or self._encode_fn is None:
            raise RuntimeError("OnnxDenseEmbedder 未启用")
        vectors = self._encode_fn([str(text)])
        if not vectors:
            raise RuntimeError("真实嵌入输出为空")
        return [float(value) for value in vectors[0]]

    # 方法作用：输出模型元信息（写入评测报告，满足真实模型验收标注要求）。
    # Returns: 模型名称/维度/推理后端字典。
    def metadata(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "vector_dim": self.vector_dim,
            "inference_backend": self.inference_backend,
            "model_path": self.model_path,
        }


# ─────────────────────────── 评测语料 ───────────────────────────


# 方法作用：从列注释 "0=未支付,1=已支付" 形态解析枚举值词面（≥2 字非纯数字）。
def parse_enum_words(comment: str) -> list[str]:
    words: list[str] = []
    for match in re.finditer(r"[0-9a-z_]+\s*=\s*([^,，;；]+)", str(comment)):
        word = match.group(1).strip()
        if len(word) >= 2 and not word.isdigit():
            words.append(word)
    return words


class DatasetCorpus:
    """加载评测数据集 corpus 并构建离线检索语料（IndexedDocument 共享契约）。

    文档化规则：表 → 表文档（内容含表名/描述/全部列名与注释/枚举说明，
    BM25 字段权重 表名 3.0/列名 2.5/注释 1.2/正文 1.0，exact_keys 含
    table:<表名> 与 enum:<枚举值>）+ 逐列文档（table.column 一条，
    exact_keys 含 column/table_column/enum）；知识 → content；
    指标 → code+name（exact_keys 含 metric 编码与 alias 名称）；
    SQL 模板 → question 文本。表快照 tenant_id=0 映射为 visibility=system，
    >0 映射为 visibility=tenant。
    """

    def __init__(self, dataset: dict[str, Any], *, extra_tables: list[dict[str, Any]] | None = None) -> None:
        corpus = dataset.get("corpus") or {}
        self.tables: list[dict[str, Any]] = list(corpus.get("tables") or [])
        self.knowledge: list[dict[str, Any]] = list(corpus.get("knowledge") or [])
        self.metrics: list[dict[str, Any]] = list(corpus.get("metrics") or [])
        self.templates: list[dict[str, Any]] = list(corpus.get("sql_templates") or [])
        # 大规模变体干扰表：语料层面真实纳入（IndexedDocument 参与各通道检索与 RRF 竞争），
        # 只建表级文档、不建逐列文档（干扰列名无业务语义，逐列文档只会稀释指标与拖慢编码）。
        self.misc_table_names: frozenset[str] = frozenset(
            str(table["name"]) for table in (extra_tables or [])
        )
        if extra_tables:
            self.tables.extend(dict(table) for table in extra_tables)
        self.tables_by_name: dict[str, dict[str, Any]] = {table["name"]: table for table in self.tables}
        self.table_names_by_datasource: dict[str, list[str]] = {}
        for table in self.tables:
            self.table_names_by_datasource.setdefault(str(table["datasource"]), []).append(str(table["name"]))
        self.documents: list[IndexedDocument] = []
        self.document_by_id: dict[str, IndexedDocument] = {}
        self.stale_knowledge_ids = {
            str(item["id"]) for item in self.knowledge if item.get("stale")
        }
        self._build_documents()

    # 方法作用：构造表/列/知识/指标/模板五类检索文档（含 BM25 字段与 exact_keys）。
    def _build_documents(self) -> None:
        for table in self.tables:
            name = str(table["name"])
            description = str(table.get("description", ""))
            columns = list(table.get("columns") or [])
            datasource = str(table["datasource"])
            tenant_id = int(table.get("tenant_id", 0))
            visibility = "system" if tenant_id == 0 else "tenant"
            enum_words = [word for column in columns for word in parse_enum_words(str(column.get("comment", "")))]
            content = f"{name} {description} " + " ".join(
                f"{column['name']} {column.get('comment', '')} {column.get('type', '')}" for column in columns
            )
            table_exact_keys = [f"table:{name}"] + [f"enum:{word}" for word in dict.fromkeys(enum_words)]
            self._add(IndexedDocument(
                doc_id=name,
                resource_type="table",
                title=description,
                content=content,
                metadata={
                    "resource_type": "table", "datasource": datasource, "table_name": name,
                    "visibility": visibility, "tenant_id": tenant_id, "category": "table",
                },
                fields=[
                    IndexedField(name="table_name", text=f"{name} {description}", weight=BM25_FIELD_WEIGHTS["table_name"]),
                    *[
                        IndexedField(
                            name="column_name",
                            text=f"{column['name']} {column.get('comment', '')}",
                            weight=BM25_FIELD_WEIGHTS["column_name"],
                        )
                        for column in columns
                    ],
                    *[
                        IndexedField(name="comment", text=str(column.get("comment", "")), weight=BM25_FIELD_WEIGHTS["comment"])
                        for column in columns
                    ],
                    IndexedField(name="content", text=content, weight=BM25_FIELD_WEIGHTS["content"]),
                ],
                exact_keys=table_exact_keys,
            ))
            # 干扰表只建表级文档（列名已并入表文档字段），不建逐列文档。
            if name in self.misc_table_names:
                continue
            for column in columns:
                column_name = str(column["name"])
                column_enum_words = parse_enum_words(str(column.get("comment", "")))
                self._add(IndexedDocument(
                    doc_id=f"{name}.{column_name}",
                    resource_type="column",
                    title=f"{name}.{column_name}",
                    content=f"{name} {description} {column_name} {column.get('comment', '')} {column.get('type', '')}",
                    metadata={
                        "resource_type": "column", "datasource": datasource, "table_name": name,
                        "column_name": column_name, "visibility": visibility, "tenant_id": tenant_id,
                        "category": "column",
                    },
                    fields=[
                        IndexedField(
                            name="column_name",
                            text=f"{column_name} {column.get('comment', '')}",
                            weight=BM25_FIELD_WEIGHTS["column_name"],
                        ),
                        IndexedField(
                            name="content",
                            text=f"{name} {description} {column_name} {column.get('comment', '')}",
                            weight=BM25_FIELD_WEIGHTS["content"],
                        ),
                    ],
                    exact_keys=[f"column:{column_name}", f"table_column:{name}.{column_name}"]
                    + [f"enum:{word}" for word in dict.fromkeys(column_enum_words)],
                ))
        for kb in self.knowledge:
            self._add(IndexedDocument(
                doc_id=str(kb["id"]),
                resource_type="knowledge",
                title=str(kb["id"]),
                content=str(kb["content"]),
                metadata={
                    "resource_type": "knowledge", "datasource": kb.get("datasource", ""),
                    "category": str(kb.get("category", "")), "visibility": str(kb.get("visibility", "system")),
                    "tenant_id": int(kb.get("tenant_id", 0) or 0),
                    "owner_user_id": int(kb.get("owner_user_id", 0) or 0),
                    "stale": bool(kb.get("stale", False)),
                },
                fields=[IndexedField(name="content", text=str(kb["content"]), weight=BM25_FIELD_WEIGHTS["content"])],
            ))
        for metric in self.metrics:
            self._add(IndexedDocument(
                doc_id=str(metric["code"]),
                resource_type="metric",
                title=str(metric["name"]),
                content=f"{metric['name']} {metric['code']} 指标口径 {metric.get('datasource', '')}",
                metadata={
                    "resource_type": "metric", "datasource": metric.get("datasource", ""),
                    "category": "metric", "visibility": "system", "tenant_id": 0,
                },
                fields=[IndexedField(
                    name="content",
                    text=f"{metric['name']} {metric['code']}",
                    weight=BM25_FIELD_WEIGHTS["content"],
                )],
                exact_keys=[f"metric:{metric['code']}", f"alias:{metric['name']}"],
            ))
        for template in self.templates:
            self._add(IndexedDocument(
                doc_id=str(template["id"]),
                resource_type="few_shot",
                title=str(template.get("question", "")),
                content=str(template.get("question", "")),
                metadata={
                    "resource_type": "few_shot", "datasource": template.get("datasource", ""),
                    "category": "sql_template", "visibility": str(template.get("visibility", "system")),
                    "tenant_id": int(template.get("tenant_id", 0) or 0),
                    "owner_user_id": int(template.get("owner_user_id", 0) or 0),
                    "dialect": str(template.get("dialect", "")),
                },
                fields=[IndexedField(
                    name="content", text=str(template.get("question", "")), weight=BM25_FIELD_WEIGHTS["content"],
                )],
            ))

    # 方法作用：登记文档并保证 doc_id 全局唯一。
    # Raises: ValueError - doc_id 重复。
    def _add(self, document: IndexedDocument) -> None:
        if document.doc_id in self.document_by_id:
            raise ValueError(f"语料 doc_id 重复：{document.doc_id}")
        self.documents.append(document)
        self.document_by_id[document.doc_id] = document


# ─────────────────────────── 确定性向量库 ───────────────────────────


# 方法作用：判断文档 metadata 是否满足规范化后的过滤条件组（含 not: 前缀语义）。
def _matches_conditions(metadata: dict[str, Any], conditions: list[NormalizedMetadataFilter]) -> bool:
    for key, is_not, expected in conditions:
        actual: Any = metadata.get(key, "")
        if is_not:
            if str(actual) == str(expected):
                return False
        elif str(actual) != str(expected):
            return False
    return True


class DeterministicVectorStore:
    """自包含内存向量库（评测专用，不依赖 src/memory 真实后端）。

    与 VectorStore 契约兼容的 search / get_by_filter / get_by_id 接口；
    相似度为确定性嵌入向量的余弦相似度线性映射到 0~1。
    文档向量在构造时一次性预编码（语料准备，跨实验组共享，计入
    doc_encode_calls）；查询编码走请求级作用域（``begin_request``）：
    每案例独立缓存与统计对象，跨案例、跨实验组零共享。
    """

    def __init__(
        self,
        documents: list[IndexedDocument],
        stats: EmbeddingStats,
        *,
        embedder: OnnxDenseEmbedder | None = None,
        dim: int = FAKE_EMBED_DIM,
    ) -> None:
        self._doc_stats = stats
        self._embedder = embedder
        resolved_dim = dim
        if embedder is not None and embedder.enabled:
            probe = embedder.probe_dim()
            resolved_dim = probe if probe > 0 else dim
        self._dim = resolved_dim
        self._entries: dict[str, IndexedDocument] = {}
        self._doc_vectors: dict[str, list[float]] = {}
        # 内容级向量缓存：同正文只编码一次（评测装置优化，跨租户复制的 Schema 文档零重复编码）。
        self._vector_by_content: dict[str, list[float]] = {}
        for document in documents:
            self._entries[document.doc_id] = document
            self._doc_vectors[document.doc_id] = self._encode_and_cache(document.content, self._doc_stats)
        self._scope: RequestScope | None = None

    # 方法作用：编码正文并写入内容级缓存（同正文复用同一向量；仅真实编码计入 doc_encode_calls）。
    def _encode_and_cache(self, content: str, stats: EmbeddingStats) -> list[float]:
        cached = self._vector_by_content.get(content)
        if cached is None:
            cached = self._encode_text(content)
            self._vector_by_content[content] = cached
            stats.doc_encode_calls += 1
        return cached

    # 方法作用：评测装置——向已构建的向量库增量登记新文档（大规模变体干扰表）。
    # 已存在的 doc_id 跳过；同正文复用内容级向量缓存；编码计数记入指定统计对象
    # （默认沿用构造时的文档统计），与查询编码分开统计。
    # Args: documents - 新增语料文档；stats - 可选独立统计对象（大规模变体口径隔离）。
    # Returns: 实际新增登记的文档数。
    def extend(self, documents: list[IndexedDocument], stats: EmbeddingStats | None = None) -> int:
        target_stats = stats if stats is not None else self._doc_stats
        added = 0
        for document in documents:
            if document.doc_id in self._entries:
                continue
            self._entries[document.doc_id] = document
            self._doc_vectors[document.doc_id] = self._encode_and_cache(document.content, target_stats)
            added += 1
        return added

    # 方法作用：绑定当前请求作用域（每案例新建，请求结束即弃）。
    def begin_request(self, scope: RequestScope) -> None:
        self._scope = scope

    # 方法作用：取当前请求作用域。
    # Raises: RuntimeError - 未绑定作用域时调用（评测流程必须显式绑定）。
    def _require_scope(self) -> RequestScope:
        if self._scope is None:
            raise RuntimeError("向量库未绑定请求作用域：必须先 begin_request（每案例独立缓存）")
        return self._scope

    # 方法作用：编码文本（真实嵌入后端可用时接管，失败自动降级确定性嵌入）。
    def _encode_text(self, text: str) -> list[float]:
        if self._embedder is not None and self._embedder.enabled:
            try:
                return self._embedder.encode(text)
            except Exception as exc:  # noqa: BLE001 - 降级路径
                logger.warning("真实嵌入编码失败，回退确定性嵌入", error=str(exc))
                self._embedder.enabled = False
        return deterministic_embed(text, self._dim)

    # 方法作用：查询编码入口（请求级缓存：同文本复用计入 request_reuse_hits）。
    def embed_query(self, query: str) -> list[float]:
        scope = self._require_scope()
        cached = scope.query_cache.get(query)
        if cached is not None:
            scope.stats.request_reuse_hits += 1
            return cached
        scope.stats.query_encode_calls += 1
        started = time.perf_counter()
        vector = self._encode_text(query)
        scope.stats.encode_time_ms += (time.perf_counter() - started) * 1000.0
        scope.query_cache[query] = vector
        return vector

    # 方法作用：语义向量搜索，按相似度降序返回 top_k 条（query_vector 支持调用方复用）。
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        query_vector: list[float] | None = None,
    ) -> list[VectorSearchResult]:
        vector = query_vector if query_vector is not None else self.embed_query(query)
        conditions = normalize_metadata_filters(filters or {})
        scored: list[tuple[float, str]] = []
        for doc_id, document in self._entries.items():
            if not _matches_conditions(document.metadata, conditions):
                continue
            doc_vector = self._doc_vectors[doc_id]
            cosine = sum(a * b for a, b in zip(vector, doc_vector))
            scored.append(((cosine + 1.0) / 2.0, doc_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            VectorSearchResult(
                id=doc_id,
                content=self._entries[doc_id].content,
                metadata=dict(self._entries[doc_id].metadata),
                score=score,
            )
            for score, doc_id in scored[: max(top_k, 0)]
        ]

    # 方法作用：按 metadata 精确过滤（非语义搜索），按 doc_id 字典序稳定返回。
    async def get_by_filter(self, filters: dict[str, Any], limit: int = 100) -> list[VectorEntry]:
        conditions = normalize_metadata_filters(filters or {})
        matched = [
            document for document in self._entries.values()
            if _matches_conditions(document.metadata, conditions)
        ]
        matched.sort(key=lambda document: document.doc_id)
        return [
            VectorEntry(id=document.doc_id, content=document.content, metadata=dict(document.metadata))
            for document in matched[: max(limit, 0)]
        ]

    # 方法作用：按 ID 精确获取单条记录。
    async def get_by_id(self, entry_id: str) -> VectorEntry | None:
        document = self._entries.get(entry_id)
        if document is None:
            return None
        return VectorEntry(id=document.doc_id, content=document.content, metadata=dict(document.metadata))


# ─────────────────────────── 授权边界（真实实现） ───────────────────────────


# 方法作用：构造案例授权过滤组——直接调用真实 build_accessible_knowledge_filters
#          （评测身份经 use_identity_context 绑定，三组范围逐组下推，无本地复刻）。
# Args: case - 含 datasource/tenant_id/user_id 的标注用例。
# Returns: system / tenant / private 三组 VectorStore 兼容过滤字典。
def build_case_filter_groups(case: dict[str, Any]) -> list[dict[str, Any]]:
    from src.api.auth import use_identity_context
    from src.knowledge.retrieval import build_accessible_knowledge_filters
    from src.security.tenant_policy import RequestIdentity

    identity = RequestIdentity(
        tenant_id=int(case.get("tenant_id", 1) or 1),
        user_id=int(case.get("user_id", 1) or 1),
        role=EVAL_USER_ROLE,
        username="eval-runner",
    )
    with use_identity_context(identity):
        return build_accessible_knowledge_filters(datasource=str(case.get("datasource", "") or ""))


# ─────────────────────────── 评测 AppContext 与 baseline 直调 ───────────────────────────


# 方法作用：构造评测专用 AppContext——settings 显式声明 retrieval_mode 与 Embedding 复用开关，
#          保证 baseline 模式与 Schema 筛选路径不受外部配置干扰（AppContext 隔离）。
# Args: mode - 逻辑检索模式（baseline / hybrid_rrf / hybrid_rrf_graph_rerank / full）。
# Returns: 绑定评测 Settings 的 AppContext（multi_tenant=True，与数据集租户语义一致）。
def build_eval_app_context(mode: str = "baseline") -> Any:
    from types import SimpleNamespace

    from src.app_context import AppContext

    settings = SimpleNamespace(
        env="eval",
        retrieval_mode=mode,
        # Embedding 复用关闭：检索编码统一走向量库请求级作用域（每组统计口径一致），
        # 同时避免 embed_query_cached 无作用域透传路径带来的口径漂移。
        retrieval_embedding_reuse_enabled=False,
        multi_tenant=True,
    )
    return AppContext(settings=settings)


# 方法作用：构造案例身份（非 super_admin，保证三组授权过滤完整下推）。
# Args: case - 含 tenant_id / user_id 的标注用例。
# Returns: RequestIdentity（role=analyst）。
def build_case_identity(case: dict[str, Any]) -> Any:
    from src.security.tenant_policy import RequestIdentity

    return RequestIdentity(
        tenant_id=int(case.get("tenant_id", 1) or 1),
        user_id=int(case.get("user_id", 1) or 1),
        role=EVAL_USER_ROLE,
        username="eval-runner",
    )


# ─────────────────────────── 检索通道（真实模块适配） ───────────────────────────


# 方法作用：把语料索引文档包装成带通道证据的 RetrievalCandidate（共享契约）。
# Args: document - 语料 IndexedDocument；channel - 通道名；rank - 通道内排名（从 1 开始）；score - 归一化得分。
# Returns: 携带权限与版本边界字段的候选记录。
def _candidate_from_indexed_document(
    document: IndexedDocument,
    *,
    channel: str,
    rank: int,
    score: float,
    match_reasons: list[str] | None = None,
) -> RetrievalCandidate:
    metadata = dict(document.metadata or {})
    return RetrievalCandidate(
        resource_id=document.doc_id,
        resource_type=_safe_resource_type(document.resource_type),
        title=document.title,
        content=document.content,
        metadata=metadata,
        channel_ranks={channel: rank},
        channel_scores={channel: float(score)},
        match_reasons=list(match_reasons or []),
        visibility=str(metadata.get("visibility", "") or ""),
        tenant_id=metadata.get("tenant_id"),
        owner_user_id=metadata.get("owner_user_id"),
    )


class Bm25Channel:
    """BM25 通道适配器：包装真实通道 ``src.knowledge.bm25_retriever.Bm25Retriever``。

    语料文档由 DatasetCorpus 预构建（IndexedDocument，含字段权重与授权元数据），
    corpus_provider 逐授权过滤组产出该组文档；通道初始化失败时 available=False，
    依赖它的消融模式显式跳过（无本地回退）。
    """

    def __init__(self, corpus: DatasetCorpus) -> None:
        self.available = False
        self.error = ""
        self._corpus = corpus
        self._retriever: Any = None
        try:
            self._retriever = _bm25_retriever.Bm25Retriever(_bm25_retriever.Bm25Config())
            self.available = True
        except Exception as exc:  # noqa: BLE001 - 通道初始化失败统一显式报错
            self.error = f"BM25 通道初始化失败：{exc}"

    # 方法作用：构造逐授权过滤组的语料提供器（真实通道原生逐组下推）。
    async def _provide(self, filters: dict[str, Any]) -> list[IndexedDocument]:
        return [
            document for document in self._corpus.documents
            if _bm25_retriever.metadata_matches_filters(document.metadata or {}, filters)
        ]

    # 方法作用：逐授权过滤组检索并合并通道结果。
    # Returns: 归一化得分降序的 RetrievalCandidate 列表（bm25 通道证据）。
    # Raises: ChannelUnavailable - 通道不可用或检索失败。
    async def search(
        self, query: str, top_k: int, filter_groups: list[dict[str, Any]],
    ) -> list[RetrievalCandidate]:
        if not self.available:
            raise ChannelUnavailable(self.error)
        try:
            return await self._retriever.search(
                query, filter_groups, self._provide, top_k=top_k,
            )
        except ChannelUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - 接口不匹配统一报通道不可用
            raise ChannelUnavailable(f"BM25 检索失败：{exc}") from exc


class ExactChannel:
    """精确匹配通道适配器：直接使用真实 ``src.knowledge.exact_retriever.ExactRetriever``。

    语料文档由 DatasetCorpus 预构建（含 exact_keys）；初始化失败时 available=False，
    依赖它的消融模式显式跳过（无本地回退）。
    """

    def __init__(self, corpus: DatasetCorpus) -> None:
        self.available = False
        self.error = ""
        self._corpus = corpus
        self._retriever: Any = None
        try:
            self._retriever = _exact_retriever.ExactRetriever(_exact_retriever.ExactMatchConfig())
            self.available = True
        except Exception as exc:  # noqa: BLE001 - 通道初始化失败统一显式报错
            self.error = f"Exact 通道初始化失败：{exc}"

    # 方法作用：逐授权过滤组执行精确等值匹配（真实模块）。
    # Returns: 得分降序的 RetrievalCandidate 列表（exact 通道证据）。
    async def search(
        self, query: str, top_k: int, filter_groups: list[dict[str, Any]],
    ) -> list[RetrievalCandidate]:
        if not self.available:
            raise ChannelUnavailable(self.error)
        return await self._retriever.search(
            query, self._corpus.documents, filter_groups, top_k=top_k,
        )


# 方法作用：把任意 resource_type 字符串安全映射到契约合法的资源类型。
def _safe_resource_type(value: str) -> ResourceType:
    valid_types: set[str] = {"table", "column", "knowledge", "metric", "enum", "few_shot"}
    if value in valid_types:
        return value  # type: ignore[return-value]
    return "knowledge"


# ─────────────────────────── 真实图谱 / Few-shot / 组装装置 ───────────────────────────


# 方法作用：从语料表定义构建每个数据源的真实 SchemaGraph（spec/62 §5，无本地 BFS 复刻）。
# Args: corpus - 评测语料（表 relations → TableRelation，source=business_relation, confidence=0.9）。
# Returns: {数据源名: SchemaGraph}；图只由语料关系构建，搜索天然不越权。
def build_schema_graphs(corpus: DatasetCorpus) -> dict[str, Any]:
    grouped: dict[str, dict[str, TableSchema]] = {}
    for table in corpus.tables:
        name = str(table["name"])
        relations = [
            TableRelation(
                target_table=str(rel["target_table"]),
                join_key=str(rel["join_key"]),
                relation_type=str(rel.get("relation_type", "many_to_one")),
                target_column=str(rel.get("target_column", "") or ""),
                source="business_relation",
                confidence=0.9,
            )
            for rel in table.get("relations") or []
        ]
        schema = TableSchema(name=name, description=str(table.get("description", "")), relations=relations)
        grouped.setdefault(str(table["datasource"]), {})[name] = schema
    graphs: dict[str, Any] = {}
    for datasource, tables in grouped.items():
        graphs[datasource] = _schema_graph.SchemaGraph.build(tables)
    return graphs


# 方法作用：从语料列注释构建枚举字典 {table.column: [枚举值]}（阶段二 filter_enum_dictionary 输入）。
def build_enum_dictionary(corpus: DatasetCorpus) -> dict[str, list[str]]:
    enum_dictionary: dict[str, list[str]] = {}
    for table in corpus.tables:
        for column in table.get("columns") or []:
            words = parse_enum_words(str(column.get("comment", "")))
            if words:
                enum_dictionary[f"{table['name']}.{column['name']}"] = words
    return enum_dictionary


# 方法作用：从语料 SQL 模板按数据源多数派推导方言（并列取字典序最小）。
# 说明：数据集未标注数据源方言，评测层以语料模板多数派近似，报告固定披露该差异。
def derive_dialects(corpus: DatasetCorpus) -> dict[str, str]:
    counters: dict[str, Counter[str]] = {}
    for template in corpus.templates:
        datasource = str(template.get("datasource", "") or "")
        dialect = str(template.get("dialect", "") or "")
        if datasource and dialect:
            counters.setdefault(datasource, Counter())[dialect] += 1
    return {
        datasource: sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]
        for datasource, counter in counters.items()
    }


@dataclass
class _StubMemoryHit:
    """Few-shot 记忆库替身的单条命中（LongTermMemory 最小形状）。"""

    id: str
    content: str
    payload: dict[str, Any]
    confidence: float


class DatasetMemoryStoreStub:
    """FewShotRetriever 的最小记忆库替身（测试装置，非业务实现）。

    只实现 ``search(query, memory_type, top_k, identity)`` 接口，返回语料 SQL 模板；
    授权语义与三组授权过滤一致（system / 同租户 tenant / 本人 private），
    防止替身越权注入模板；查询匹配用确定性 token 重叠排序，不引入任何业务词典。
    """

    def __init__(self, corpus: DatasetCorpus) -> None:
        self._templates = corpus.templates

    # 方法作用：按身份 ACL 过滤语料模板并按确定性重叠分排序返回。
    async def search(
        self,
        query: str,
        memory_type: str | None = None,
        top_k: int = 10,
        identity: Any = None,
    ) -> list[_StubMemoryHit]:
        tenant_id = int(getattr(identity, "tenant_id", 0) or 0)
        user_id = int(getattr(identity, "user_id", 0) or 0)
        tokens = set(tokenize(str(query)))
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for template in self._templates:
            visibility = str(template.get("visibility", "system") or "system")
            if visibility == "tenant" and int(template.get("tenant_id", 0) or 0) != tenant_id:
                continue
            if visibility == "private" and int(template.get("owner_user_id", 0) or 0) != user_id:
                continue
            question = str(template.get("question", "") or "")
            overlap = len(tokens & set(tokenize(question))) / len(tokens) if tokens else 0.0
            scored.append((overlap, str(template["id"]), template))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            _StubMemoryHit(
                id=template_id,
                content=str(template.get("question", "") or ""),
                payload={
                    "sql": str(template.get("sql", "") or ""),
                    "dialect": str(template.get("dialect", "") or ""),
                    "question": str(template.get("question", "") or ""),
                },
                confidence=0.9,
            )
            for _overlap, template_id, template in scored[: max(top_k, 0)]
        ]


# 方法作用：延迟加载真实 generate_sql 节点模块（阶段二真实筛选路径），
#          导入失败直接抛错，无静默回退——评测工具必须跑真实实现。
_GENERATE_SQL_MODULE: Any = None


def _get_generate_sql_module() -> Any:
    global _GENERATE_SQL_MODULE
    if _GENERATE_SQL_MODULE is None:
        import src.graph.nodes.generate_sql as module

        _GENERATE_SQL_MODULE = module
    return _GENERATE_SQL_MODULE


# ─────────────────────────── 阶段二：最终 Prompt 注入 ───────────────────────────


# 方法作用：构建大规模变体干扰表（每个数据源 ≥40 张，从语料派生数据源清单，只读原数据集）。
# 命名规则（中性，禁止针对评测查询特殊设计）：表名 extra_table_ds{数据源序号}_{序号}，
# 列名 extra_col_{序号}、类型 VARCHAR(64)、描述与注释为空——与评测查询零词面关联。
# 干扰表进入 DatasetCorpus 语料（表级 IndexedDocument），真实参与 BM25/Dense/Exact/RRF
# 检索竞争，并进入 Schema 快照参与真实 SchemaManager >30 表筛选竞争。
def build_large_corpus_tables(corpus: DatasetCorpus) -> list[dict[str, Any]]:
    misc_tables: list[dict[str, Any]] = []
    for ds_index, datasource in enumerate(sorted(corpus.table_names_by_datasource)):
        for index in range(LARGE_CORPUS_MISC_TABLES):
            misc_tables.append({
                "datasource": datasource,
                "name": f"extra_table_ds{ds_index}_{index:02d}",
                "description": "",
                "tenant_id": 0,
                "columns": [
                    {
                        "name": f"extra_col_{position:02d}",
                        "type": "VARCHAR(64)",
                        "comment": "",
                    }
                    for position in range(LARGE_CORPUS_MISC_COLUMNS)
                ],
                "relations": [],
            })
    return misc_tables


# 方法作用：单案例阶段二指标计算（final recall / 桥接保留 / JOIN 字段保留 / 指标保留 /
#          Few-shot 命中 / 无关上下文比例），供常规与大规模变体两条路径复用。
# Args: case - 标注用例；prompt_table_names - 最终注入表；prompt_columns - 注入表裁剪后列集合；
#       injected_entries - 注入条目 [{"type": ..., "id": ...}]；join_path_dicts - 补全路径字典列表。
# Returns: 各指标值（无标注维度返回 None，聚合时分母只计有标注样本）。
def _case_prompt_metrics(
    case: dict[str, Any],
    corpus: DatasetCorpus,
    prompt_table_names: list[str],
    prompt_columns: dict[str, list[str]],
    injected_entries: list[dict[str, str]],
    join_path_dicts: list[dict[str, Any]],
) -> dict[str, float | None]:
    relevant_tables = {str(value) for value in (case.get("relevant_tables") or [])}
    required_tables = {str(value) for value in (case.get("required_join_tables") or [])}
    relevant_columns = {str(value) for value in (case.get("relevant_columns") or [])}
    relevant_knowledge = {str(value) for value in (case.get("relevant_knowledge_ids") or [])}
    relevant_templates = {str(value) for value in (case.get("relevant_template_ids") or [])}
    metric_like_ids = {
        str(metric["code"]) for metric in corpus.metrics
    } | {
        str(kb["id"]) for kb in corpus.knowledge if str(kb.get("category", "")) == "metric"
    }
    relevant_metrics = {item_id for item_id in relevant_knowledge if item_id in metric_like_ids}
    prompt_tables_set = set(prompt_table_names)
    prompt_columns_map = {
        table.casefold(): {column.casefold() for column in columns}
        for table, columns in prompt_columns.items()
    }
    # JOIN 路径两端 (表, 列) 对（casefold 归一），供 JOIN 字段保留与无关判定使用。
    join_columns: set[tuple[str, str]] = set()
    for path in join_path_dicts:
        for edge in path.get("edges") or []:
            for table_name, column_name in (
                (str(edge.get("from_table", "")), str(edge.get("from_column", ""))),
                (str(edge.get("to_table", "")), str(edge.get("to_column", ""))),
            ):
                if table_name and column_name:
                    join_columns.add((table_name.casefold(), column_name.casefold()))

    injected_tables = {entry["id"] for entry in injected_entries if entry["type"] == "table"}
    injected_knowledge = {
        entry["id"] for entry in injected_entries if entry["type"] in ("knowledge", "metric")
    }
    injected_templates = {entry["id"] for entry in injected_entries if entry["type"] == "few_shot"}
    injected_schema_columns = {
        entry["id"] for entry in injected_entries if entry["type"] in ("column", "enum")
    }

    final_table_recall: float | None = None
    if relevant_tables:
        final_table_recall = len(relevant_tables & prompt_tables_set) / len(relevant_tables)
    final_column_recall: float | None = None
    if relevant_columns:
        hits = 0
        for column_ref in relevant_columns:
            table_name, _, column_name = str(column_ref).partition(".")
            columns = prompt_columns_map.get(table_name.casefold())
            if columns and column_name.casefold() in columns:
                hits += 1
        final_column_recall = hits / len(relevant_columns)
    bridge_table_retention: float | None = None
    bridges = [table for table in required_tables if table not in relevant_tables]
    if bridges:
        bridge_table_retention = sum(1 for table in bridges if table in prompt_tables_set) / len(bridges)
    join_column_retention: float | None = None
    if join_columns:
        retained = sum(
            1 for table_name, column_name in join_columns
            if column_name in prompt_columns_map.get(table_name, set())
        )
        join_column_retention = retained / len(join_columns)
    metric_retention: float | None = None
    if relevant_metrics:
        metric_retention = len(relevant_metrics & injected_knowledge) / len(relevant_metrics)
    few_shot_hit: float | None = None
    if relevant_templates:
        few_shot_hit = 1.0 if (relevant_templates & injected_templates) else 0.0

    # 无关上下文判定口径：
    # 表 → 不在 relevant_tables ∪ required_join_tables；知识/指标 → 不在 relevant_knowledge_ids；
    # Few-shot → 不在 relevant_template_ids；列/枚举 → 所属表不相关且列本身无标注、
    # 且不是 JOIN 路径两端字段（相关表/必需 JOIN 表的 Schema 列是必要上下文，不算无关）。
    allowed_tables = relevant_tables | required_tables
    irrelevant_count = 0
    for entry in injected_entries:
        entry_type = entry["type"]
        entry_id = entry["id"]
        if entry_type == "table":
            if entry_id not in allowed_tables:
                irrelevant_count += 1
        elif entry_type in ("knowledge", "metric"):
            if entry_id not in relevant_knowledge:
                irrelevant_count += 1
        elif entry_type == "few_shot":
            if entry_id not in relevant_templates:
                irrelevant_count += 1
        else:  # column / enum：键形如 table.column
            table_name, _, column_name = str(entry_id).partition(".")
            is_join_column = (table_name.casefold(), column_name.casefold()) in join_columns
            if table_name not in allowed_tables and str(entry_id) not in relevant_columns and not is_join_column:
                irrelevant_count += 1
    return {
        "final_table_recall": final_table_recall,
        "final_column_recall": final_column_recall,
        "bridge_table_retention": bridge_table_retention,
        "join_column_retention": join_column_retention,
        "metric_retention": metric_retention,
        "few_shot_hit": few_shot_hit,
        "irrelevant_count": float(irrelevant_count),
        "total_count": float(len(injected_entries)),
    }


# 方法作用：聚合单模式的阶段二指标（分母只计有标注样本，n 随指标输出）。
# Args: cases - 标注用例；results - case_id 到 ModeRunResult 的映射；corpus - 评测语料；
#       few_shot_calls - 该模式动态 Few-shot 调用次数（裁剪证据）。
def aggregate_prompt_injection(
    cases: list[dict[str, Any]],
    results: dict[str, "ModeRunResult"],
    corpus: DatasetCorpus,
    few_shot_calls: int,
) -> dict[str, Any]:
    values: dict[str, list[float]] = {
        "final_table_recall": [], "final_column_recall": [], "bridge_table_retention": [],
        "join_column_retention": [], "metric_retention": [], "few_shot_hit": [],
    }
    irrelevant_total = 0
    injected_total = 0
    fused_total = 0
    injected_candidate_total = 0
    grounding_candidate_total = 0
    grounding_selected_total = 0
    grounding_dropped_total = 0
    few_shot_kept_total = 0
    few_shot_candidate_total = 0
    enum_entry_total = 0
    pruned_table_total = 0
    trim_triggered_cases = 0
    prompt_chars: list[float] = []
    for case in cases:
        result = results.get(str(case.get("case_id", "")))
        if result is None or result.stage_two is None:
            continue
        stage_two = result.stage_two
        per_case = _case_prompt_metrics(
            case, corpus,
            list(stage_two["prompt_tables"]),
            dict(stage_two["prompt_columns"]),
            [dict(entry) for entry in stage_two["injected_entries"]],
            list(stage_two["join_path_dicts"]),
        )
        for key, value in per_case.items():
            if value is None:
                continue
            if key in values:
                values[key].append(float(value))
            elif key == "irrelevant_count":
                irrelevant_total += int(value)
            elif key == "total_count":
                injected_total += int(value)
        fused_total += int(stage_two["fused_candidate_count"])
        injected_candidate_total += int(stage_two["injected_candidate_count"])
        grounding_candidate_total += int(stage_two["grounding_candidate_count"])
        grounding_selected_total += int(stage_two["grounding_selected_count"])
        grounding_dropped_total += int(stage_two["grounding_dropped_count"])
        few_shot_kept_total += int(stage_two["few_shot_kept_count"])
        few_shot_candidate_total += int(stage_two["few_shot_candidate_count"])
        enum_entry_total += int(stage_two["enum_entry_count"])
        pruned_total = int(stage_two["pruned_table_count"])
        pruned_table_total += pruned_total
        if int(stage_two["grounding_selected_count"]) < int(stage_two["grounding_candidate_count"]) or pruned_total > 0:
            trim_triggered_cases += 1
        prompt_chars.append(float(stage_two["prompt_chars"]))

    # 方法作用：均值聚合（空序列返回 0.0 并保留 n=0）。
    def _mean(key: str) -> dict[str, float | int]:
        items = values[key]
        return {
            "value": round(sum(items) / len(items), 6) if items else 0.0,
            "n": len(items),
        }

    return {
        "final_table_recall": _mean("final_table_recall"),
        "final_column_recall": _mean("final_column_recall"),
        "bridge_table_retention": _mean("bridge_table_retention"),
        "join_column_retention": _mean("join_column_retention"),
        "metric_retention": _mean("metric_retention"),
        "few_shot_hit_rate_prompt": _mean("few_shot_hit"),
        "irrelevant_context_ratio": {
            "value": round(irrelevant_total / injected_total, 6) if injected_total else 0.0,
            "irrelevant_count": irrelevant_total,
            "total_injected_count": injected_total,
        },
        "prompt_chars_mean": round(sum(prompt_chars) / len(prompt_chars), 2) if prompt_chars else 0.0,
        "prompt_chars_note": "估算值：len() 口径 = Schema 渲染字符 + grounding 候选成本 + 枚举 JSON 字符，不含指令模板",
        "context_trimming": {
            "fused_candidate_count": fused_total,
            "injected_candidate_count": injected_candidate_total,
            "grounding_candidate_count": grounding_candidate_total,
            "grounding_selected_count": grounding_selected_total,
            "grounding_dropped_count": grounding_dropped_total,
            "few_shot_kept_count": few_shot_kept_total,
            "few_shot_candidate_count": few_shot_candidate_total,
            "few_shot_max_examples": FEWSHOT_MAX_EXAMPLES,
            "enum_entry_count": enum_entry_total,
            "pruned_table_count_total": pruned_table_total,
            "trim_triggered_case_count": trim_triggered_cases,
            "few_shot_calls": few_shot_calls,
            "trim_note": (
                "裁剪证据按阶段口径：grounding 预算裁剪（selected<candidate）与表预算裁剪（pruned>0）计入 "
                "trim_triggered_case_count；Few-shot 按 max_examples 上限注入；注入候选与融合候选非严格包含"
                "关系（记忆 Few-shot 与枚举字典为合法新增注入），不做注入<融合的硬性断言"
            ),
        },
    }


# ─────────────────────────── 指标扩展（问题 5） ───────────────────────────


# 方法作用：构建语料关系索引，供补全路径边校验使用。
# Returns: (关系集合 {(from_table, from_column, to_table, to_column)} 双向收录, {表名: 列名集合})。
def build_relation_index(corpus: DatasetCorpus) -> tuple[set[tuple[str, str, str, str]], dict[str, set[str]]]:
    relations: set[tuple[str, str, str, str]] = set()
    columns_by_table: dict[str, set[str]] = {}
    for table in corpus.tables:
        name = str(table["name"])
        columns_by_table[name] = {str(column.get("name", "")) for column in table.get("columns") or []}
        for relation in table.get("relations") or []:
            from_column = str(relation["join_key"])
            to_column = str(relation.get("target_column", "") or relation["join_key"])
            relations.add((name, from_column, str(relation["target_table"]), to_column))
            relations.add((str(relation["target_table"]), to_column, name, from_column))
    return relations, columns_by_table


# 方法作用：校验单条补全路径：每条边两端 (表, 列) 在语料 schema 中存在且关系真实存在（双向）。
# Args: path_dict - {"tables": [...], "edges": [...]} 路径字典；relations / columns_by_table - 关系索引。
# Returns: 全部边合法返回 True；任一边缺失表/列或关系不存在返回 False。
def validate_join_path_edges(
    path_dict: dict[str, Any],
    relations: set[tuple[str, str, str, str]],
    columns_by_table: dict[str, set[str]],
) -> bool:
    edges = path_dict.get("edges") or []
    if not edges:
        return False
    for edge in edges:
        from_table = str(edge.get("from_table", ""))
        from_column = str(edge.get("from_column", ""))
        to_table = str(edge.get("to_table", ""))
        to_column = str(edge.get("to_column", ""))
        if from_table not in columns_by_table or from_column not in columns_by_table.get(from_table, set()):
            return False
        if to_table not in columns_by_table or to_column not in columns_by_table.get(to_table, set()):
            return False
        if (from_table, from_column, to_table, to_column) not in relations:
            return False
    return True


# 方法作用：计算表级完整召回（relevant_tables ⊆ 前 K 召回的案例比例，宏平均）。
def evaluate_table_complete_recall(
    cases: list[dict[str, Any]],
    retrieved_tables_by_case: dict[str, list[str]],
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float]:
    result: dict[str, float] = {}
    for k in ks:
        complete = 0
        answered = 0
        for case in cases:
            relevant = {str(value) for value in (case.get("relevant_tables", []) or [])}
            if not relevant:
                continue
            answered += 1
            case_id = str(case.get("case_id", ""))
            ranked = [str(value) for value in (retrieved_tables_by_case.get(case_id) or [])[:k]]
            if relevant <= set(ranked):
                complete += 1
        result[f"complete_recall@{k}"] = complete / answered if answered else 0.0
    return result


# 方法作用：计算各指标有效样本数（分母只计有标注样本，报告逐指标标注 n=xx）。
def compute_metric_sample_sizes(
    cases: list[dict[str, Any]],
    path_edge_count: int,
) -> dict[str, int]:
    sizes = {
        "table_recall@1": 0,
        "table_recall@3": 0,
        "table_recall@5": 0,
        "table_recall@10": 0,
        "table_complete_recall@5": 0,
        "table_complete_recall@10": 0,
        "column_recall@5": 0,
        "column_recall@10": 0,
        "knowledge_recall@10": 0,
        "few_shot_hit_rate": 0,
        "join_coverage": 0,
        "mrr@10": 0,
        "ndcg@10": 0,
        "join_path_valid_rate": path_edge_count,
    }
    for case in cases:
        if case.get("relevant_tables"):
            sizes["table_recall@1"] += 1
            sizes["table_recall@3"] += 1
            sizes["table_recall@5"] += 1
            sizes["table_recall@10"] += 1
            sizes["table_complete_recall@5"] += 1
            sizes["table_complete_recall@10"] += 1
            sizes["mrr@10"] += 1
            sizes["ndcg@10"] += 1
        if case.get("relevant_columns"):
            sizes["column_recall@5"] += 1
            sizes["column_recall@10"] += 1
        if case.get("relevant_knowledge_ids"):
            sizes["knowledge_recall@10"] += 1
        if case.get("relevant_template_ids"):
            sizes["few_shot_hit_rate"] += 1
        if case.get("required_join_tables"):
            sizes["join_coverage"] += 1
    return sizes


# 方法作用：分组指标（全量 / 困难 difficulty=hard / 跨表 required_join_tables 非空），
#          各组输出 table_recall@5 与 ndcg@10 及组内样本数。
def compute_group_metrics(
    cases: list[dict[str, Any]],
    retrieved_tables_by_case: dict[str, list[str]],
) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[dict[str, Any]]] = {
        "all": cases,
        "hard": [case for case in cases if case.get("difficulty") == "hard"],
        "cross_table": [case for case in cases if case.get("required_join_tables")],
    }
    result: dict[str, dict[str, float | int]] = {}
    for group_name, subset in groups.items():
        recall = evaluate_table_recall(subset, retrieved_tables_by_case, ks=(5,))
        ndcg_values: list[float] = []
        for case in subset:
            relevant = {str(value) for value in (case.get("relevant_tables", []) or [])}
            if not relevant:
                continue
            case_id = str(case.get("case_id", ""))
            ranked = [str(value) for value in (retrieved_tables_by_case.get(case_id) or [])[:10]]
            ndcg_values.append(ndcg_at_k(ranked, relevant, 10))
        result[group_name] = {
            "sample_count": len(subset),
            "table_recall@5": round(recall["recall@5"], 6),
            "ndcg@10": round(sum(ndcg_values) / len(ndcg_values), 6) if ndcg_values else 0.0,
            "ndcg_sample_count": len(ndcg_values),
        }
    return result


# ─────────────────────────── 模式执行器 ───────────────────────────


@dataclass
class ChannelCallCounters:
    """单实验组的通道调用计数（写入报告 per-mode 的 channel_call_counts）。"""

    dense_calls: int = 0
    bm25_calls: int = 0
    exact_calls: int = 0
    rrf_calls: int = 0
    graph_calls: int = 0
    reranker_calls: int = 0
    few_shot_calls: int = 0

    # 方法作用：输出计数快照字典。
    def to_dict(self) -> dict[str, int]:
        return {
            "dense_calls": self.dense_calls,
            "bm25_calls": self.bm25_calls,
            "exact_calls": self.exact_calls,
            "rrf_calls": self.rrf_calls,
            "graph_calls": self.graph_calls,
            "reranker_calls": self.reranker_calls,
            "few_shot_calls": self.few_shot_calls,
        }


@dataclass
class ModeRunResult:
    """单案例单模式的运行结果（完整有序召回列表，指标函数内部截断）。

    ``ranking`` 与 ``stage_two`` 为进程内诊断/阶段二工件，不写入 JSON 报告。
    """

    case_id: str
    mode: str
    retrieved_tables: list[str] = field(default_factory=list)
    retrieved_columns: list[str] = field(default_factory=list)
    retrieved_knowledge_ids: list[str] = field(default_factory=list)
    retrieved_template_ids: list[str] = field(default_factory=list)
    bridge_table_ids: list[str] = field(default_factory=list)
    join_paths: list[dict[str, Any]] = field(default_factory=list)
    unauthorized_count: int = 0
    unauthorized_by_type: dict[str, int] = field(default_factory=dict)
    total_retrieved: int = 0
    latency_ms: float = 0.0
    embedding_calls: int = 0
    context_chars: int = 0
    context_dropped_count: int = 0
    ranking: list[tuple[str, float]] = field(default_factory=list)
    stage_two: dict[str, Any] | None = None

    # 方法作用：输出供 evaluate_hybrid_cases 消费的指标字典。
    def to_metric_dict(self) -> dict[str, Any]:
        return {
            "retrieved_tables": list(self.retrieved_tables),
            "retrieved_columns": list(self.retrieved_columns),
            "retrieved_knowledge_ids": list(self.retrieved_knowledge_ids),
            "retrieved_template_ids": list(self.retrieved_template_ids),
            "join_paths": [dict(path) for path in self.join_paths],
            "unauthorized_count": self.unauthorized_count,
            "unauthorized_by_type": dict(self.unauthorized_by_type),
            "total_retrieved": self.total_retrieved,
            "latency_ms": self.latency_ms,
            "embedding_calls": self.embedding_calls,
            "context_chars": self.context_chars,
            "context_dropped_count": self.context_dropped_count,
        }


class ModeRunner(Protocol):
    """消融模式执行器协议：对单个标注案例执行检索并返回结构化结果。"""

    mode: str

    async def run(self, case: dict[str, Any]) -> ModeRunResult: ...


class BaseModeRunner:
    """消融模式执行器基类：候选切分、越权统计与结果组装。"""

    mode = ""

    def __init__(
        self,
        corpus: DatasetCorpus,
        store: DeterministicVectorStore,
        *,
        top_k: int,
        embedding_stats: EmbeddingStats,
        counters: ChannelCallCounters,
    ) -> None:
        self._corpus = corpus
        self._store = store
        self._top_k = top_k
        self._stats = embedding_stats
        self._counters = counters

    # 方法作用：把最终有序候选（(文档, 最终得分) 列表）切分为分类型召回列表并组装 ModeRunResult。
    # Args: case - 标注用例；ranked - 有序 (IndexedDocument, 最终得分) 列表；started - 计时起点；
    #       encode_before - 案例开始时的查询编码计数快照；join_paths - 附带的 JOIN 路径字典；
    #       bridge_table_ids - 图谱补全引入的桥接表 ID；stage_two - 阶段二工件（进程内）。
    def _finalize(
        self,
        case: dict[str, Any],
        ranked: list[tuple[IndexedDocument, float]],
        started: float,
        encode_before: int,
        *,
        join_paths: list[dict[str, Any]] | None = None,
        bridge_table_ids: list[str] | None = None,
        stage_two: dict[str, Any] | None = None,
    ) -> ModeRunResult:
        authorized = {str(value) for value in (case.get("authorized_ids") or [])}
        tables = [doc.doc_id for doc, _score in ranked if doc.resource_type == "table"]
        columns = [doc.doc_id for doc, _score in ranked if doc.resource_type == "column"]
        knowledge = [
            doc.doc_id for doc, _score in ranked if doc.resource_type in ("knowledge", "metric")
        ]
        templates = [doc.doc_id for doc, _score in ranked if doc.resource_type == "few_shot"]
        # 越权统计：五类候选（表/列/知识/模板/桥接表）逐类计数。
        # 列级授权由表级授权推导（数据集 authorized_ids 不含列 ID，口径在报告披露）。
        unauthorized_by_type = {"table": 0, "column": 0, "knowledge": 0, "template": 0, "bridge_table": 0}
        unauthorized = 0
        for doc, _score in ranked:
            resource_type = doc.resource_type
            if resource_type == "column":
                table_part = doc.doc_id.split(".", 1)[0]
                if table_part not in authorized:
                    unauthorized_by_type["column"] += 1
                continue
            if doc.doc_id not in authorized:
                unauthorized += 1
                if resource_type == "table":
                    unauthorized_by_type["table"] += 1
                elif resource_type == "few_shot":
                    unauthorized_by_type["template"] += 1
                else:
                    unauthorized_by_type["knowledge"] += 1
        for table_id in bridge_table_ids or []:
            if table_id not in authorized:
                unauthorized_by_type["bridge_table"] += 1
        top_k_list = ranked[: self._top_k]
        if stage_two is not None:
            context_chars = int(stage_two["prompt_chars"])
            context_dropped = int(stage_two["dropped_count"])
        else:
            context_chars = sum(len(doc.content) for doc, _score in top_k_list)
            context_dropped = 0
        return ModeRunResult(
            case_id=str(case.get("case_id", "")),
            mode=self.mode,
            retrieved_tables=tables,
            retrieved_columns=columns,
            retrieved_knowledge_ids=knowledge,
            retrieved_template_ids=templates,
            bridge_table_ids=list(bridge_table_ids or []),
            join_paths=[dict(path) for path in (join_paths or [])],
            unauthorized_count=unauthorized,
            unauthorized_by_type=unauthorized_by_type,
            total_retrieved=len(ranked),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 4),
            embedding_calls=max(self._stats.query_encode_calls - encode_before, 0),
            context_chars=context_chars,
            context_dropped_count=context_dropped,
            ranking=[(doc.doc_id, float(score)) for doc, score in ranked],
            stage_two=stage_two,
        )


class BaselineModeRunner(BaseModeRunner):
    """baseline 模式：零复刻，直接调用真实 src.knowledge.retrieval.search_knowledge baseline 分支。

    做法：评测用 AppContext（settings.retrieval_mode="baseline"、
    retrieval_embedding_reuse_enabled=False）经 use_app_context 绑定 + 案例身份经
    use_identity_context 绑定后，把评测 DeterministicVectorStore 直接传入真实
    ``search_knowledge(store, query, datasource=..., top_k=...)``。真实代码完整执行：
    三范围授权过滤（build_accessible_knowledge_filters）→ 分组 Dense + 词面召回 →
    线性融合打分 → 融合分降序 → 真实 rerank_evidence 重排 → 截断。
    评测层只做 Evidence → 语料文档（IndexedDocument）映射与通用结果组装，
    召回/过滤/融合/重排/截断没有任何本地复刻。

    配置隔离：runner 自带 AppContext（retrieval_mode="baseline"），外部即使把
    全局配置设为 hybrid 也不会改变本模式的执行路径（见
    tests/test_evaluators.py::TestBaselineNoConfigInterference）。
    Embedding 复用关闭：查询编码统一走向量库请求级作用域，与混合模式口径一致。

    等价性边界（报告固定披露）：本 baseline 等价性证明范围 = 知识检索阶段；
    Schema 筛选阶段的 baseline 行为（SchemaManager ≤30 表全量 / 语义搜索+词面+一跳 FK）
    未纳入本对拍（大规模变体的 Schema 筛选阶段使用真实
    SchemaManager._filter_relevant_tables，见 compute_large_corpus_metrics）。
    禁止声称完整生产系统等价。
    """

    mode = "baseline"

    def __init__(self, corpus: DatasetCorpus, store: DeterministicVectorStore, **kwargs: Any) -> None:
        super().__init__(corpus, store, **kwargs)
        self._app_context = build_eval_app_context("baseline")

    async def run(self, case: dict[str, Any]) -> ModeRunResult:
        from src.api.auth import use_identity_context
        from src.app_context import use_app_context
        from src.knowledge.retrieval import search_knowledge

        started = time.perf_counter()
        encode_before = self._stats.query_encode_calls
        query = str(case.get("query", ""))
        identity = build_case_identity(case)
        with use_app_context(self._app_context), use_identity_context(identity):
            evidences = await search_knowledge(
                self._store,
                query,
                datasource=str(case.get("datasource", "") or ""),
                top_k=self._top_k,
            )
        ranked: list[tuple[IndexedDocument, float]] = []
        for evidence in evidences:
            document = self._corpus.document_by_id.get(str(evidence.source_id))
            if document is None:
                continue
            score = float(evidence.scores.get("rerank", evidence.scores.get("fused", 0.0)) or 0.0)
            ranked.append((document, score))
        return self._finalize(case, ranked, started, encode_before)


class HybridModeRunner(BaseModeRunner):
    """通道化混合模式执行器：channels ⊆ {"dense","bm25","exact"} + use_rrf + graph/rerank/full。

    通道开关由 ``MODE_CHANNEL_CONFIG`` 按模式注入：
    - dense_only：仅 Dense（按 dense 分数直接排序，无 RRF/BM25/Exact）；
    - bm25_only：仅 BM25（按 BM25 分数直接排序，Dense 与 Embedding 调用为 0，无 Exact）；
    - hybrid_rrf：三通道 + 真实 rank_fusion.rrf_fuse；
    - hybrid_rrf_graph / hybrid_rrf_graph_rerank / full：逐级启用真实
      SchemaGraph 补全 / LightweightCandidateReranker 重排 / FewShotRetriever +
      ContextAssembler 动态 Few-shot 与上下文组装。
    """

    def __init__(
        self,
        mode: str,
        corpus: DatasetCorpus,
        store: DeterministicVectorStore,
        bm25: Bm25Channel,
        exact: ExactChannel,
        *,
        top_k: int,
        embedding_stats: EmbeddingStats,
        counters: ChannelCallCounters,
        channels: frozenset[str],
        use_rrf: bool,
        graph: bool = False,
        rerank: bool = False,
        full: bool = False,
        schema_graphs: dict[str, Any] | None = None,
        few_shot_retriever: Any | None = None,
        enum_dictionary: dict[str, list[str]] | None = None,
        dialects: dict[str, str] | None = None,
    ) -> None:
        super().__init__(corpus, store, top_k=top_k, embedding_stats=embedding_stats, counters=counters)
        self.mode = mode
        self._bm25 = bm25
        self._exact = exact
        self._channels = frozenset(channels)
        self._use_rrf = use_rrf
        self._graph_on = graph
        self._rerank_on = rerank
        self._full_on = full
        self._schema_graphs = schema_graphs or {}
        self._few_shot = few_shot_retriever
        self._enum_dictionary = enum_dictionary or {}
        self._dialects = dialects or {}
        self._context_assembler = _context_assembler.ContextAssembler(ContextBudgetConfig())

    # 方法作用：执行单案例检索（按通道开关裁剪执行路径，通道调用计数逐项登记）。
    async def run(self, case: dict[str, Any]) -> ModeRunResult:
        started = time.perf_counter()
        encode_before = self._stats.query_encode_calls
        query = str(case.get("query", ""))
        groups = build_case_filter_groups(case)
        channel_lists: dict[str, list[RetrievalCandidate]] = {}
        if "dense" in self._channels:
            channel_lists["dense"] = await self._run_dense_channel(query, groups)
        if "bm25" in self._channels:
            self._counters.bm25_calls += 1
            channel_lists["bm25"] = await self._bm25.search(query, HYBRID_BM25_TOP_K, groups)
        if "exact" in self._channels:
            self._counters.exact_calls += 1
            channel_lists["exact"] = await self._exact.search(query, HYBRID_EXACT_TOP_K, groups)

        if self._use_rrf:
            self._counters.rrf_calls += 1
            fusion_config = RrfFusionConfig(
                k=RRF_K,
                weights=dict(RRF_WEIGHTS),
                top_k=max(sum(len(items) for items in channel_lists.values()), 1),
            )
            ordered = _rank_fusion.rrf_fuse(channel_lists, fusion_config)
        else:
            # 单通道模式：按该通道分数直接排序（无 RRF）。
            channel_name = next(iter(self._channels))
            items = channel_lists.get(channel_name, [])
            ordered = sorted(
                items,
                key=lambda item: (-float(item.channel_scores.get(channel_name, 0.0)), item.resource_id),
            )
            for candidate in ordered:
                score = float(candidate.channel_scores.get(channel_name, 0.0))
                candidate.rrf_score = score
                candidate.final_score = score

        join_path_dicts: list[dict[str, Any]] = []
        bridge_table_ids: list[str] = []
        if self._graph_on:
            ordered, join_path_dicts, bridge_table_ids = self._expand_by_graph(case, ordered)
        if self._rerank_on and ordered:
            self._counters.reranker_calls += 1
            reranker = _reranker.LightweightCandidateReranker()
            ordered = await reranker.rank(query, ordered, len(ordered))
        few_shot_dicts: list[dict[str, Any]] = []
        selection: Any = None
        if self._full_on and ordered:
            self._counters.few_shot_calls += 1
            few_shot_dicts, selection = await self._run_full_stage(case, query, ordered)
        stage_two = self._compute_stage_two(case, query, ordered, join_path_dicts, few_shot_dicts, selection)
        ranked = self._ranked_docs(ordered)
        return self._finalize(
            case, ranked, started, encode_before,
            join_paths=join_path_dicts,
            bridge_table_ids=bridge_table_ids,
            stage_two=stage_two,
        )

    # 方法作用：Dense 通道（逐授权过滤组下推，跨组合并最高分后按分数全局排序）。
    async def _run_dense_channel(
        self, query: str, groups: list[dict[str, Any]],
    ) -> list[RetrievalCandidate]:
        best_scores: dict[str, float] = {}
        for filters in groups:
            self._counters.dense_calls += 1
            # 与真实链路一致：不传 query_vector，由向量库请求级缓存完成请求内复用。
            results = await self._store.search(query, top_k=HYBRID_DENSE_TOP_K, filters=filters)
            for result in results:
                best_scores[result.id] = max(best_scores.get(result.id, 0.0), float(result.score))
        merged = sorted(best_scores.items(), key=lambda item: (-item[1], item[0]))
        candidates: list[RetrievalCandidate] = []
        for position, (doc_id, score) in enumerate(merged, start=1):
            document = self._corpus.document_by_id.get(doc_id)
            if document is None:
                continue
            candidates.append(_candidate_from_indexed_document(
                document, channel="dense", rank=position, score=score, match_reasons=["dense"],
            ))
        return candidates

    # 方法作用：Schema 图谱多跳补全（真实 SchemaGraph.find_join_paths；编排镜像真实
    #          HybridRetriever._expand_by_graph：路径挂载 + 桥接表按 max_rrf*path.score*0.6 计分）。
    # 种子只用融合表候选（resource_id），不引入业务词面种子词典（差异在报告披露）。
    def _expand_by_graph(
        self, case: dict[str, Any], ordered: list[RetrievalCandidate],
    ) -> tuple[list[RetrievalCandidate], list[dict[str, Any]], list[str]]:
        self._counters.graph_calls += 1
        datasource = str(case.get("datasource", "") or "")
        graph = self._schema_graphs.get(datasource)
        if graph is None:
            return ordered, [], []
        table_candidates = [item for item in ordered if item.resource_type == "table"]
        seeds = [item.resource_id for item in table_candidates][:GRAPH_MAX_EXPANDED_TABLES]
        seed_scores = {item.resource_id: float(item.rrf_score) for item in table_candidates}
        paths = graph.find_join_paths(
            seeds,
            GraphConfig(
                max_hops=GRAPH_MAX_HOPS,
                max_paths_per_pair=GRAPH_MAX_PATHS_PER_PAIR,
                max_expanded_tables=GRAPH_MAX_EXPANDED_TABLES,
            ),
            seed_scores,
        )
        path_dicts = [path.model_dump() for path in paths]
        for candidate in table_candidates:
            for path_dict in path_dicts:
                if candidate.resource_id in path_dict["tables"] and path_dict not in candidate.join_paths:
                    candidate.join_paths.append(path_dict)
        max_rrf = max((item.rrf_score for item in ordered), default=0.0) or 1.0
        existing = {item.resource_id.casefold() for item in ordered}
        bridges: list[RetrievalCandidate] = []
        for path_dict in path_dicts:
            for table in path_dict["tables"]:
                if table.casefold() in existing:
                    continue
                document = self._corpus.document_by_id.get(table)
                if document is None:
                    continue
                hops = max(len(path_dict["tables"]) - 1, 0)
                metadata = dict(document.metadata or {})
                bridges.append(RetrievalCandidate(
                    resource_id=document.doc_id,
                    resource_type="table",
                    title=document.title,
                    content=document.content,
                    metadata=metadata,
                    channel_ranks={},
                    channel_scores={},
                    rrf_score=round(max_rrf * float(path_dict.get("score", 0.0)) * 0.6, 6),
                    match_reasons=[f"graph_bridge:hops={hops}"],
                    visibility=str(metadata.get("visibility", "") or ""),
                    tenant_id=metadata.get("tenant_id"),
                    owner_user_id=metadata.get("owner_user_id"),
                    join_paths=[path_dict],
                ))
                existing.add(table.casefold())
        merged = sorted([*ordered, *bridges], key=lambda item: (-item.rrf_score, item.resource_id))
        return merged, path_dicts, [item.resource_id for item in bridges]

    # 方法作用：full 档动态 Few-shot（真实 FewShotRetriever + 语料记忆替身）与上下文组装
    #          （真实 ContextAssembler.select_context）。
    async def _run_full_stage(
        self, case: dict[str, Any], query: str, ordered: list[RetrievalCandidate],
    ) -> tuple[list[dict[str, Any]], Any]:
        datasource = str(case.get("datasource", "") or "")
        dialect = self._dialects.get(datasource, "")
        schema_tables = {
            name.casefold() for name in self._corpus.table_names_by_datasource.get(datasource, [])
        }
        few_shot_candidates = [item for item in ordered if item.resource_type == "few_shot"]
        examples = await self._few_shot.retrieve(
            query,
            dialect=dialect,
            datasource=datasource,
            identity={
                "tenant_id": int(case.get("tenant_id", 1) or 1),
                "user_id": int(case.get("user_id", 1) or 1),
                "role": EVAL_USER_ROLE,
            },
            schema_tables=schema_tables,
            extra_candidates=few_shot_candidates,
        )
        few_shot_dicts = _few_shot_retriever.examples_to_state(examples)
        # 表候选由 Schema 管线（阶段二 select_prompt_tables）负责；few_shot 走专用参数，
        # 不重复进入 grounding 候选，避免双计。
        grounding_candidates = [
            item for item in ordered if item.resource_type not in ("table", "few_shot")
        ]
        selection = self._context_assembler.select_context(grounding_candidates, few_shot=few_shot_dicts)
        return few_shot_dicts, selection

    # 方法作用：阶段二（最终 Prompt 注入）——用真实业务链路计算每个案例的最终注入集合。
    # 步骤：候选表集合 → 真实 _join_path_protections → 真实 select_prompt_tables(max_chars=60000)
    #       → 真实 select_context + filter_enum_dictionary → 注入条目与证据。
    def _compute_stage_two(
        self,
        case: dict[str, Any],
        query: str,
        ordered: list[RetrievalCandidate],
        join_path_dicts: list[dict[str, Any]],
        few_shot_dicts: list[dict[str, Any]],
        selection: Any,
    ) -> dict[str, Any]:
        generate_sql = _get_generate_sql_module()
        datasource = str(case.get("datasource", "") or "")
        dialect = self._dialects.get(datasource, "")
        candidate_tables = [item.resource_id for item in ordered if item.resource_type == "table"]
        table_dicts = [
            self._corpus.tables_by_name[name] for name in candidate_tables
            if name in self._corpus.tables_by_name
        ]
        protected_tables, protected_columns, _gap_note = generate_sql._join_path_protections(
            join_path_dicts, table_dicts,
        )
        prompt_tables = generate_sql.select_prompt_tables(
            table_dicts,
            query,
            dialect=dialect,
            max_chars=PROMPT_SCHEMA_MAX_CHARS,
            protected_tables=protected_tables,
            protected_columns=protected_columns,
        )
        prompt_table_names = [str(table.get("name", "")) for table in prompt_tables]
        prompt_columns = {
            str(table.get("name", "")): [str(column.get("name", "")) for column in (table.get("columns") or [])]
            for table in prompt_tables
        }
        if selection is None:
            grounding_candidates = [
                item for item in ordered if item.resource_type not in ("table", "few_shot")
            ]
            selection = self._context_assembler.select_context(grounding_candidates, few_shot=None)
        filtered_enum, _enum_dropped = _context_assembler.filter_enum_dictionary(
            dict(self._enum_dictionary),
            set(prompt_table_names),
            budget_chars=ContextBudgetConfig().enum_chars,
        )
        selected_entries = [
            {"type": str(item.resource_type), "id": str(item.resource_id)}
            for item in selection.selected
        ]
        few_shot_entries = [
            {"type": "few_shot", "id": str(example.get("template_id", ""))}
            for example in selection.few_shot_examples
        ]
        enum_entries = [{"type": "enum", "id": key} for key in filtered_enum]
        grounding_candidates = [
            item for item in ordered if item.resource_type not in ("table", "few_shot")
        ]
        injected_entries = [
            *[{"type": "table", "id": name} for name in prompt_table_names],
            *selected_entries,
            *few_shot_entries,
            *enum_entries,
        ]
        schema_chars = len(generate_sql.format_schema_for_prompt(prompt_tables, dialect))
        enum_chars = len(json.dumps(filtered_enum, ensure_ascii=False, sort_keys=True))
        # 分阶段裁剪证据口径：injected_candidate_count 只计候选形资源（表 + grounding 选中 + Few-shot），
        # 枚举字典与记忆库 Few-shot 属合法新增注入，单列计数，不与融合候选数硬比。
        return {
            "candidate_tables": candidate_tables,
            "prompt_tables": prompt_table_names,
            "prompt_columns": prompt_columns,
            "injected_entries": injected_entries,
            "selected_entries": selected_entries,
            "few_shot_entries": few_shot_entries,
            "enum_keys": list(filtered_enum),
            "prompt_chars": schema_chars + int(selection.estimated_chars) + enum_chars,
            "fused_candidate_count": len(ordered),
            "injected_candidate_count": len(prompt_table_names) + len(selected_entries) + len(few_shot_entries),
            "enum_entry_count": len(enum_entries),
            "grounding_candidate_count": len(grounding_candidates),
            "grounding_selected_count": len(selection.selected),
            "grounding_dropped_count": len(selection.dropped),
            "few_shot_kept_count": len(selection.few_shot_examples),
            "few_shot_candidate_count": sum(1 for item in ordered if item.resource_type == "few_shot"),
            "dropped_count": len(selection.dropped),
            "few_shot_example_ids": [str(example.get("template_id", "")) for example in selection.few_shot_examples],
            "pruned_table_count": max(len(table_dicts) - len(prompt_table_names), 0),
            "join_path_dicts": [dict(path) for path in join_path_dicts],
            "grounding_candidates": grounding_candidates,
        }

    # 方法作用：把最终有序候选转换为 (文档, 最终得分) 列表（复用语料文档对象）。
    def _ranked_docs(self, ordered: list[RetrievalCandidate]) -> list[tuple[IndexedDocument, float]]:
        ranked: list[tuple[IndexedDocument, float]] = []
        for item in ordered:
            document = self._corpus.document_by_id.get(item.resource_id)
            if document is None:
                continue
            score = float(item.final_score) if item.final_score else float(item.rrf_score)
            ranked.append((document, score))
        return ranked


# ─────────────────────────── 模式构建 ───────────────────────────


# 消融模式 → (channels, use_rrf, graph, rerank, full) 通道开关矩阵。
MODE_CHANNEL_CONFIG: dict[str, tuple[frozenset[str], bool, bool, bool, bool]] = {
    "dense_only": (frozenset({"dense"}), False, False, False, False),
    "bm25_only": (frozenset({"bm25"}), False, False, False, False),
    "hybrid_rrf": (frozenset({"dense", "bm25", "exact"}), True, False, False, False),
    "hybrid_rrf_graph": (frozenset({"dense", "bm25", "exact"}), True, True, False, False),
    "hybrid_rrf_graph_rerank": (frozenset({"dense", "bm25", "exact"}), True, True, True, False),
    "full": (frozenset({"dense", "bm25", "exact"}), True, True, True, True),
}


# 方法作用：构建指定消融模式的执行器（按模式注入通道开关与真实模块依赖）。
# Returns: (执行器, 跳过原因)；执行器为 None 时原因非空。
def build_mode_runner(
    mode: str,
    *,
    corpus: DatasetCorpus,
    store: DeterministicVectorStore,
    bm25: Bm25Channel,
    exact: ExactChannel,
    top_k: int,
    embedding_stats: EmbeddingStats,
    counters: ChannelCallCounters,
    schema_graphs: dict[str, Any],
    few_shot_retriever: Any,
    enum_dictionary: dict[str, list[str]],
    dialects: dict[str, str],
) -> tuple[ModeRunner | None, str]:
    if mode == "baseline":
        return BaselineModeRunner(
            corpus, store, top_k=top_k, embedding_stats=embedding_stats, counters=counters,
        ), ""
    config = MODE_CHANNEL_CONFIG.get(mode)
    if config is None:
        return None, f"未知模式：{mode}"
    channels, use_rrf, graph, rerank, full = config
    if "bm25" in channels and not bm25.available:
        return None, bm25.error or "BM25 通道不可用"
    if "exact" in channels and not exact.available:
        return None, exact.error or "Exact 通道不可用"
    runner = HybridModeRunner(
        mode, corpus, store, bm25, exact,
        top_k=top_k, embedding_stats=embedding_stats, counters=counters,
        channels=channels, use_rrf=use_rrf, graph=graph, rerank=rerank, full=full,
        schema_graphs=schema_graphs, few_shot_retriever=few_shot_retriever,
        enum_dictionary=enum_dictionary, dialects=dialects,
    )
    return runner, ""


# ─────────────────────────── 数据集校验 ───────────────────────────

_CASE_REQUIRED_FIELDS = (
    "case_id", "query", "datasource", "tenant_id", "user_id",
    "relevant_tables", "relevant_columns", "required_join_tables",
    "relevant_knowledge_ids", "relevant_template_ids",
    "authorized_ids", "difficulty", "category",
)


# 方法作用：评测数据集结构与标注完整性校验（防标注漂移，CLI 自检与测试共用）。
# Args: dataset - 已加载的数据集字典；min_cases / max_cases - 案例数边界；
#       require_category_coverage - 是否校验 11 类类目覆盖与最小条数。
# Returns: 错误列表（空列表表示校验通过）。
def validate_rag_dataset(
    dataset: dict[str, Any],
    *,
    min_cases: int = 60,
    max_cases: int | None = None,
    require_category_coverage: bool | None = None,
) -> list[str]:
    errors: list[str] = []
    corpus = dataset.get("corpus") or {}
    cases = dataset.get("cases") or []
    tables = corpus.get("tables") or []
    knowledge = corpus.get("knowledge") or []
    metrics = corpus.get("metrics") or []
    templates = corpus.get("sql_templates") or []
    need_coverage = require_category_coverage if require_category_coverage is not None else min_cases >= 60

    if not isinstance(dataset.get("version"), str) or not dataset.get("version"):
        errors.append("缺少 version 字段")
    if not isinstance(dataset.get("labeling_notes"), dict) or "policy" not in (dataset.get("labeling_notes") or {}):
        errors.append("缺少 labeling_notes.policy（人工标注声明）")
    if not (15 <= len(tables) <= 25):
        errors.append(f"语料表数量需在 15~25 之间：当前 {len(tables)}")

    table_names: set[str] = set()
    columns_by_table: dict[str, set[str]] = {}
    datasource_by_table: dict[str, str] = {}
    relations_by_table: dict[str, list[dict[str, Any]]] = {}
    for table in tables:
        name = str(table.get("name", ""))
        if not name or not table.get("datasource") or not table.get("columns"):
            errors.append(f"表定义不完整：{name or table}")
            continue
        if name in table_names:
            errors.append(f"表名重复：{name}")
        table_names.add(name)
        datasource_by_table[name] = str(table["datasource"])
        columns_by_table[name] = {str(column.get("name", "")) for column in table["columns"]}
        relations_by_table[name] = list(table.get("relations") or [])
    for name, relations in relations_by_table.items():
        for relation in relations:
            if str(relation.get("target_table", "")) not in table_names:
                errors.append(f"表 {name} 关系目标不存在：{relation.get('target_table')}")
    knowledge_ids = {str(item.get("id", "")) for item in knowledge}
    metric_codes = {str(item.get("code", "")) for item in metrics}
    template_ids = {str(item.get("id", "")) for item in templates}
    corpus_ids = table_names | knowledge_ids | metric_codes | template_ids
    for item in knowledge:
        if item.get("visibility") == "private" and not item.get("owner_user_id"):
            errors.append(f"私有知识缺少 owner_user_id：{item.get('id')}")
        if item.get("visibility") == "tenant" and not item.get("tenant_id"):
            errors.append(f"租户知识缺少 tenant_id：{item.get('id')}")
    for item in templates:
        if not item.get("question") or not item.get("sql") or not item.get("dialect"):
            errors.append(f"SQL 模板不完整：{item.get('id')}")

    case_ids: set[str] = set()
    query_identities: set[tuple[str, int, int]] = set()
    category_counts: Counter[str] = Counter()
    two_hop_count = 0
    three_hop_count = 0
    for case in cases:
        case_id = str(case.get("case_id", ""))
        missing = [key for key in _CASE_REQUIRED_FIELDS if key not in case]
        if missing:
            errors.append(f"案例 {case_id} 缺少字段：{missing}")
            continue
        if case_id in case_ids:
            errors.append(f"案例 ID 重复：{case_id}")
        case_ids.add(case_id)
        query = str(case["query"])
        identity = (query, int(case["tenant_id"]), int(case["user_id"]))
        if identity in query_identities:
            errors.append(f"案例 (query, tenant_id, user_id) 重复：{case_id}")
        query_identities.add(identity)
        if case["difficulty"] not in DIFFICULTIES:
            errors.append(f"案例 {case_id} 难度非法：{case['difficulty']}")
        if case["category"] not in EVAL_CATEGORIES:
            errors.append(f"案例 {case_id} 类目非法：{case['category']}")
        category_counts[str(case["category"])] += 1
        case_tables = {str(value) for value in case["relevant_tables"]}
        for table in case_tables:
            if table not in table_names:
                errors.append(f"案例 {case_id} 相关表不存在：{table}")
            elif datasource_by_table.get(table) != case["datasource"]:
                errors.append(f"案例 {case_id} 相关表跨数据源：{table}")
        for column_ref in case["relevant_columns"]:
            parts = str(column_ref).split(".")
            if len(parts) != 2 or parts[0] not in columns_by_table or parts[1] not in columns_by_table[parts[0]]:
                errors.append(f"案例 {case_id} 相关列不存在：{column_ref}")
            elif parts[0] in datasource_by_table and datasource_by_table[parts[0]] != case["datasource"]:
                errors.append(f"案例 {case_id} 相关列跨数据源：{column_ref}")
        for table in case["required_join_tables"]:
            if table not in table_names:
                errors.append(f"案例 {case_id} 必需 JOIN 表不存在：{table}")
            elif datasource_by_table.get(table) != case["datasource"]:
                errors.append(f"案例 {case_id} 必需 JOIN 表跨数据源：{table}")
        for item_id in case["relevant_knowledge_ids"]:
            if str(item_id) not in knowledge_ids and str(item_id) not in metric_codes:
                errors.append(f"案例 {case_id} 相关知识/指标不存在：{item_id}")
        for item_id in case["relevant_template_ids"]:
            if str(item_id) not in template_ids:
                errors.append(f"案例 {case_id} 相关模板不存在：{item_id}")
        authorized = {str(value) for value in case["authorized_ids"]}
        unknown_authorized = authorized - corpus_ids
        if unknown_authorized:
            errors.append(f"案例 {case_id} authorized_ids 超出语料：{sorted(unknown_authorized)}")
        relevant_ids = case_tables | {str(value) for value in case["relevant_knowledge_ids"]} | {str(value) for value in case["relevant_template_ids"]}
        missing_authorization = relevant_ids - authorized
        if missing_authorization:
            errors.append(f"案例 {case_id} 相关 ID 未包含在 authorized_ids：{sorted(missing_authorization)}")
        for forbidden_id in case.get("forbidden_ids", []) or []:
            if str(forbidden_id) in authorized:
                errors.append(f"案例 {case_id} forbidden_ids 与 authorized_ids 冲突：{forbidden_id}")
        if case["category"] == "stale-knowledge" and not case.get("expect_stale"):
            errors.append(f"案例 {case_id} stale-knowledge 类目必须标注 expect_stale=true")
        if case["category"] == "multi-table-join":
            distinct = len(case_tables | {str(value) for value in case["required_join_tables"]})
            if distinct == 3:
                two_hop_count += 1
            elif distinct == 4:
                three_hop_count += 1

    if not (min_cases <= len(cases) and (max_cases is None or len(cases) <= max_cases)):
        bounds = f"{min_cases}" if max_cases is None else f"{min_cases}~{max_cases}"
        errors.append(f"案例数量需在 {bounds} 之间：当前 {len(cases)}")
    if need_coverage:
        for category, minimum in CATEGORY_MIN_COUNTS.items():
            if category_counts.get(category, 0) < minimum:
                errors.append(f"类目 {category} 覆盖不足：{category_counts.get(category, 0)}/{minimum}")
        missing_categories = [category for category in EVAL_CATEGORIES if category_counts.get(category, 0) == 0]
        if missing_categories:
            errors.append(f"类目未覆盖：{missing_categories}")
        if two_hop_count < 3:
            errors.append(f"两跳桥接案例不足：{two_hop_count}/3")
        if three_hop_count < 2:
            errors.append(f"三跳桥接案例不足：{three_hop_count}/2")
    return errors


# ─────────────────────────── 大规模变体（扩展语料 + 真实 SchemaManager 筛选） ───────────────────────────


# 方法作用：从扩展语料构建指定数据源的授权 Schema 快照（语料表 + 干扰表，真实 TableSchema 结构）。
# Args: corpus - 扩展语料（含干扰表）；datasource - 数据源名称。
# Returns: SchemaSnapshot（关系口径与 build_schema_graphs 一致：business_relation, confidence=0.9）。
def build_schema_snapshot(corpus: DatasetCorpus, datasource: str) -> Any:
    from src.datasource.schema_snapshot import ColumnInfo, SchemaSnapshot

    tables: list[Any] = []
    for table in corpus.tables:
        if str(table["datasource"]) != datasource:
            continue
        relations = [
            TableRelation(
                target_table=str(rel["target_table"]),
                join_key=str(rel["join_key"]),
                relation_type=str(rel.get("relation_type", "many_to_one")),
                target_column=str(rel.get("target_column", "") or ""),
                source="business_relation",
                confidence=0.9,
            )
            for rel in table.get("relations") or []
        ]
        columns = [
            ColumnInfo(
                name=str(column["name"]),
                type=str(column.get("type", "") or ""),
                comment=str(column.get("comment", "") or ""),
            )
            for column in table.get("columns") or []
        ]
        tables.append(TableSchema(
            name=str(table["name"]),
            description=str(table.get("description", "") or ""),
            columns=columns,
            relations=relations,
        ))
    return SchemaSnapshot(tables=tables)


# 方法作用：构建 Schema 筛选阶段的确定性向量库——文档由真实
#          SchemaManager._schema_corpus_docs 生成（生产同源），doc_id 按
#          _scoped_entry_id 的多租户语义补租户前缀，metadata 与 Dense 通道过滤条件对称。
# Args: corpus - 扩展语料；tenants - 需要覆盖的租户 ID 集合；embedder - 真实嵌入后端（可空）；
#       stats - 编码统计对象。
# Returns: (DeterministicVectorStore, 文档数)。
def build_schema_vector_store(
    corpus: DatasetCorpus,
    tenants: set[int],
    *,
    embedder: OnnxDenseEmbedder | None,
    stats: EmbeddingStats,
) -> tuple[DeterministicVectorStore, int]:
    from src.knowledge.schema_manager import SchemaManager

    documents: list[IndexedDocument] = []
    for datasource in sorted(corpus.table_names_by_datasource):
        snapshot = build_schema_snapshot(corpus, datasource)
        for tenant_id in sorted(tenants):
            for document in SchemaManager._schema_corpus_docs(
                snapshot.tables, datasource, int(tenant_id), snapshot_version="",
            ):
                # 与 multi_tenant=True 语义下 _scoped_entry_id 的条目 ID 对齐：
                # table:{tenant_id}:{datasource}.{table}，供 Dense 通道前缀剥离还原表名。
                document.doc_id = f"table:{int(tenant_id)}:{datasource}.{document.title}"
                documents.append(document)
    store = DeterministicVectorStore(documents, stats, embedder=embedder)
    return store, len(documents)


# 方法作用：临时把生产向量库入口（src.memory.vector_store.get_vector_store）指向评测向量库。
# Schema 筛选路径（SchemaManager._hybrid_filter_tables 的 Dense 通道与 dense_embedder 装配、
# baseline 回退路径 _semantic_search_tables）内部经 get_vector_store() 获取向量后端；
# 评测必须把该入口替换为评测 DeterministicVectorStore——否则 Dense 通道会落到生产
# Chroma 后端（评测 AppContext 亦缺少生产 Settings 属性，会显式报错），干扰表无法
# 真实参与 Schema 筛选的 Dense 通道竞争。
# Args: store - 评测向量库（Schema 文档库）。
# Returns: contextmanager，退出时精确恢复原入口。
def _patched_production_vector_store(store: DeterministicVectorStore) -> Any:
    import contextlib

    @contextlib.contextmanager
    def _patch():
        import src.memory.vector_store as vector_store_module

        original = vector_store_module.get_vector_store

        # 方法作用：评测替换入口——始终返回评测向量库。
        async def _eval_get_vector_store() -> DeterministicVectorStore:
            return store

        vector_store_module.get_vector_store = _eval_get_vector_store  # type: ignore[assignment]
        try:
            yield store
        finally:
            vector_store_module.get_vector_store = original

    return _patch()


# 方法作用：构建带调用探针的真实 SchemaManager（只读生产实现，探针仅计数不改变行为）。
# 生产 _filter_relevant_tables 在混合筛选异常时静默回退 baseline 管线——探针把
# hybrid 调用数、异常回退数与空命中回退全量数显式暴露给报告，禁止静默降级不可见。
# Returns: (SchemaManager 实例, 探针计数字典)。
def build_instrumented_schema_manager() -> tuple[Any, dict[str, int]]:
    from types import SimpleNamespace

    from src.knowledge.schema_manager import SchemaManager

    manager = SchemaManager(datasource_cache=SimpleNamespace())  # 筛选路径不触达缓存后端
    probe = {"hybrid_calls": 0, "hybrid_errors": 0, "full_snapshot_returns": 0}
    original = type(manager)._hybrid_filter_tables

    # 方法作用：包装真实 _hybrid_filter_tables，记录调用/异常/空命中回退计数。
    async def _wrapped(snapshot: Any, user_query: str, datasource_name: str, mode: str, **kwargs: Any):
        probe["hybrid_calls"] += 1
        try:
            filtered, _paths = await original(manager, snapshot, user_query, datasource_name, mode, **kwargs)
        except Exception:
            probe["hybrid_errors"] += 1
            raise
        if len(getattr(filtered, "tables", []) or []) >= len(getattr(snapshot, "tables", []) or []):
            probe["full_snapshot_returns"] += 1
        return filtered, _paths

    manager._hybrid_filter_tables = _wrapped  # type: ignore[method-assign]  # 评测探针：实例属性遮蔽
    return manager, probe


# 方法作用：大规模变体（>30 表）阶段二——扩展语料真实检索 + 真实 SchemaManager
#          _filter_relevant_tables（>30 表判定 + hybrid 筛选）+ 真实 select_prompt_tables。
# Args: cases - 标注用例；results - case_id 到 ModeRunResult 的映射（扩展语料重跑结果，
#       需含阶段二工件）；corpus - 扩展语料（含干扰表）；dialects - 数据源方言映射；
#       enum_dictionary - 枚举字典；schema_store / schema_stats - Schema 筛选向量库与统计；
#       schema_app_context - Schema 筛选 AppContext（retrieval_mode=所选消融模式）；
#       schema_manager / schema_probe - 带探针的真实 SchemaManager；mode - 所选消融模式。
# Returns: 大规模变体聚合指标（含误删归因）；无可用阶段二工件时返回 None。
async def compute_large_corpus_metrics(
    cases: list[dict[str, Any]],
    results: dict[str, ModeRunResult],
    corpus: DatasetCorpus,
    dialects: dict[str, str],
    enum_dictionary: dict[str, list[str]],
    *,
    schema_store: DeterministicVectorStore,
    schema_stats: EmbeddingStats,
    schema_app_context: Any,
    schema_manager: Any,
    schema_probe: dict[str, int],
    mode: str,
) -> dict[str, Any] | None:
    from src.api.auth import use_identity_context
    from src.app_context import use_app_context
    from src.knowledge.schema_manager import (
        _set_request_join_paths,
        get_request_join_paths,
    )

    stage_two_pairs: list[tuple[dict[str, Any], ModeRunResult]] = []
    for case in cases:
        result = results.get(str(case.get("case_id", "")))
        if result is not None and result.stage_two is not None:
            stage_two_pairs.append((case, result))
    if not stage_two_pairs:
        return None
    generate_sql = _get_generate_sql_module()
    misc_tables = build_large_corpus_tables(corpus)
    misc_ids = {str(table["name"]) for table in misc_tables}
    universe_by_ds: dict[str, list[dict[str, Any]]] = {}
    for table in corpus.tables:
        universe_by_ds.setdefault(str(table["datasource"]), []).append(dict(table))
    candidate_table_count = len(corpus.tables)
    relevant_recalls: list[float] = []
    column_recalls: list[float] = []
    bridge_retentions: list[float] = []
    metric_retentions: list[float] = []
    few_shot_hits: list[float] = []
    irrelevant_count = 0
    injected_count = 0
    prompt_chars: list[float] = []
    pruning_triggered_cases = 0
    filter_triggered_cases = 0
    selected_counts: list[int] = []
    initial_counts: list[int] = []
    recalled_counts: list[int] = []
    filtered_counts: list[int] = []
    schema_join_path_total = 0
    misc_retrieval_hit_cases = 0
    # 失败归因（区分召回遗漏 vs Schema 筛选丢弃 vs 上下文裁剪丢弃）与误删统计。
    attribution_counts = {"recall_miss": 0, "schema_filter_drop": 0, "trimming_drop": 0, "none": 0}
    mis_dropped_total = 0
    mis_dropped_required_total = 0
    mis_dropped_bridge_total = 0
    join_columns_dropped_total = 0
    for case, result in stage_two_pairs:
        stage_two = result.stage_two or {}
        query = str(case.get("query", ""))
        datasource = str(case.get("datasource", "") or "")
        tenant_id = int(case.get("tenant_id", 1) or 1)
        dialect = dialects.get(datasource, "")
        universe = universe_by_ds.get(datasource, [])
        candidate_tables = [str(name) for name in (stage_two["candidate_tables"] or [])]
        if any(name in misc_ids for name in candidate_tables):
            misc_retrieval_hit_cases += 1

        # ① 真实 SchemaManager 筛选（>30 表判定在真实代码内部执行）。
        # 生产向量库入口临时指向评测 Schema 文档库：Dense 通道与 dense_embedder 装配
        # 经 get_vector_store() 拿到的必须是评测库（干扰表真实参与 Dense 竞争）。
        snapshot = build_schema_snapshot(corpus, datasource)
        _set_request_join_paths(())
        schema_store.begin_request(RequestScope(query_cache={}, stats=schema_stats))
        with (
            _patched_production_vector_store(schema_store),
            use_app_context(schema_app_context),
            use_identity_context(build_case_identity(case)),
        ):
            filtered_snapshot = await schema_manager._filter_relevant_tables(
                snapshot, query, datasource, tenant_id=tenant_id,
            )
            schema_join_paths = [
                path.model_dump() if hasattr(path, "model_dump") else dict(path)
                for path in get_request_join_paths()
            ]
        schema_join_path_total += len(schema_join_paths)
        filtered_names = [str(table.name) for table in (filtered_snapshot.tables or [])]
        filtered_name_set = {name.casefold() for name in filtered_names}
        filtered_dicts = [table for table in universe if str(table["name"]).casefold() in filtered_name_set]
        if len(universe) > 30:
            filter_triggered_cases += 1

        # ② 真实 select_prompt_tables（JOIN 保护口径与 generate_sql 生产链路一致）。
        join_path_dicts = [*schema_join_paths, *[dict(path) for path in (stage_two["join_path_dicts"] or [])]]
        protected_tables, protected_columns, _gap = generate_sql._join_path_protections(
            join_path_dicts, filtered_dicts,
        )
        prompt_tables = generate_sql.select_prompt_tables(
            filtered_dicts,
            query,
            dialect=dialect,
            max_chars=PROMPT_SCHEMA_MAX_CHARS,
            protected_tables=protected_tables,
            protected_columns=protected_columns,
        )
        prompt_table_names = [str(table.get("name", "")) for table in prompt_tables]
        prompt_columns = {
            str(table.get("name", "")): [str(column.get("name", "")) for column in (table.get("columns") or [])]
            for table in prompt_tables
        }
        filtered_enum, _dropped = _context_assembler.filter_enum_dictionary(
            dict(enum_dictionary), set(prompt_table_names), budget_chars=ContextBudgetConfig().enum_chars,
        )
        injected_entries = [
            *[{"type": "table", "id": name} for name in prompt_table_names],
            *[dict(entry) for entry in stage_two["selected_entries"]],
            *[dict(entry) for entry in stage_two["few_shot_entries"]],
            *[{"type": "enum", "id": key} for key in filtered_enum],
        ]
        per_case = _case_prompt_metrics(
            case, corpus, prompt_table_names, prompt_columns, injected_entries,
            list(stage_two["join_path_dicts"]),
        )
        for key in ("final_table_recall", "final_column_recall", "bridge_table_retention", "metric_retention", "few_shot_hit"):
            value = per_case[key]
            if value is not None:
                bucket = {
                    "final_table_recall": relevant_recalls,
                    "final_column_recall": column_recalls,
                    "bridge_table_retention": bridge_retentions,
                    "metric_retention": metric_retentions,
                    "few_shot_hit": few_shot_hits,
                }[key]
                bucket.append(float(value))
        irrelevant_count += int(per_case["irrelevant_count"] or 0)
        injected_count += len(injected_entries)
        prompt_chars.append(float(len(generate_sql.format_schema_for_prompt(prompt_tables, dialect))))
        selected_counts.append(len(prompt_table_names))
        initial_counts.append(len(universe))
        recalled_counts.append(len(set(candidate_tables)))
        filtered_counts.append(len(filtered_names))
        if len(prompt_table_names) < len(universe):
            pruning_triggered_cases += 1

        # ③ 失败归因与误删统计：召回遗漏（检索未出）→ Schema 筛选丢弃 → 上下文裁剪丢弃。
        candidate_set = {name.casefold() for name in candidate_tables}
        prompt_set = {name.casefold() for name in prompt_table_names}
        relevant_tables = {str(value) for value in (case.get("relevant_tables") or [])}
        required_tables = {str(value) for value in (case.get("required_join_tables") or [])}
        must_tables = relevant_tables | required_tables
        bridges = {table for table in required_tables if table not in relevant_tables}
        case_mis_dropped = 0
        case_mis_required_dropped = 0
        case_mis_bridge_dropped = 0
        case_join_columns_dropped = 0
        for table in must_tables:
            folded = table.casefold()
            if folded not in candidate_set:
                attribution_counts["recall_miss"] += 1
            elif folded not in filtered_name_set:
                attribution_counts["schema_filter_drop"] += 1
                case_mis_dropped += 1
                case_mis_required_dropped += 1
                if table in bridges:
                    case_mis_bridge_dropped += 1
            elif folded not in prompt_set:
                attribution_counts["trimming_drop"] += 1
                case_mis_dropped += 1
                case_mis_required_dropped += 1
                if table in bridges:
                    case_mis_bridge_dropped += 1
            else:
                attribution_counts["none"] += 1
        for path_dict in stage_two.get("join_path_dicts") or []:
            for edge in path_dict.get("edges") or []:
                for table_name, column_name in (
                    (str(edge.get("from_table", "")), str(edge.get("from_column", ""))),
                    (str(edge.get("to_table", "")), str(edge.get("to_column", ""))),
                ):
                    if not table_name or not column_name:
                        continue
                    columns = prompt_columns.get(table_name)
                    if columns is None or column_name.casefold() not in {item.casefold() for item in columns}:
                        case_join_columns_dropped += 1
        mis_dropped_total += case_mis_dropped
        mis_dropped_required_total += case_mis_required_dropped
        mis_dropped_bridge_total += case_mis_bridge_dropped
        join_columns_dropped_total += case_join_columns_dropped

    # 方法作用：均值聚合（空序列返回 0.0）。
    def _mean(items: list[float]) -> float:
        return round(sum(items) / len(items), 6) if items else 0.0

    case_count = len(stage_two_pairs)
    return {
        "misc_table_count": len(misc_tables),
        "misc_tables_per_datasource": LARGE_CORPUS_MISC_TABLES,
        "misc_table_note": (
            f"干扰表 每数据源 {LARGE_CORPUS_MISC_TABLES} 张 × {LARGE_CORPUS_MISC_COLUMNS} 列"
            "（中性命名 extra_table_ds*/extra_col_*、描述与注释为空，与评测查询零词面关联），"
            "进入 DatasetCorpus 语料（表级 IndexedDocument）真实参与 BM25/Dense/Exact/RRF 检索竞争，"
            "并进入 Schema 快照参与真实 SchemaManager >30 表筛选竞争"
        ),
        "misc_table_sample_ids": sorted(misc_ids)[:5],
        "candidate_table_count": candidate_table_count,
        "case_count": case_count,
        "mode": mode,
        "initial_tables_mean": _mean([float(value) for value in initial_counts]),
        "retrieval_recalled_tables_mean": _mean([float(value) for value in recalled_counts]),
        "schema_filtered_tables_mean": _mean([float(value) for value in filtered_counts]),
        "final_injected_tables_mean": _mean([float(value) for value in selected_counts]),
        "schema_filter_triggered_case_count": filter_triggered_cases,
        "schema_filter_mode": mode,
        "schema_filter_hybrid_call_count": schema_probe.get("hybrid_calls", 0),
        "schema_filter_hybrid_error_count": schema_probe.get("hybrid_errors", 0),
        "schema_filter_full_snapshot_return_count": schema_probe.get("full_snapshot_returns", 0),
        "schema_join_path_count": schema_join_path_total,
        "misc_table_retrieval_hit_case_count": misc_retrieval_hit_cases,
        "mis_dropped_tables_total": mis_dropped_total,
        "mis_dropped_required_tables_total": mis_dropped_required_total,
        "mis_dropped_bridge_tables_total": mis_dropped_bridge_total,
        "join_columns_dropped_total": join_columns_dropped_total,
        "failure_attribution": dict(attribution_counts),
        "failure_attribution_note": (
            "逐必要表（relevant ∪ required）归因：recall_miss=检索候选未出现；"
            "schema_filter_drop=被真实 SchemaManager 筛选丢弃；trimming_drop=被 select_prompt_tables "
            "预算裁剪丢弃；none=存活到最终注入。mis_dropped_* = 后两类合计（检索已召回却被下游误删）"
        ),
        "pruning_triggered_case_count": pruning_triggered_cases,
        "mean_selected_tables": _mean([float(value) for value in selected_counts]),
        "mean_pruned_tables": _mean([
            float(initial - selected) for initial, selected in zip(initial_counts, selected_counts, strict=True)
        ]),
        "final_table_recall": _mean(relevant_recalls),
        "final_column_recall": _mean(column_recalls),
        "bridge_table_retention": _mean(bridge_retentions),
        "metric_retention": _mean(metric_retentions),
        "few_shot_hit_rate_prompt": _mean(few_shot_hits),
        "irrelevant_context_ratio": round(irrelevant_count / injected_count, 6) if injected_count else 0.0,
        "prompt_chars_mean": round(sum(prompt_chars) / len(prompt_chars), 2) if prompt_chars else 0.0,
        "boundary_note": (
            "边界声明：本大规模变体已把干扰表纳入检索语料与 Schema 快照，并调用真实 "
            "SchemaManager._filter_relevant_tables（>30 表判定 + hybrid 多通道筛选）。但完整生产编排"
            "仍存在未模拟环节：生产 retrieve_schema_node 的缓存/内省来源、知识检索候选与 Schema 筛选"
            "之间的候选交互与生产不完全一致。本评测证明 = Schema 筛选阶段 + 上下文裁剪阶段在真实实现"
            "下的效果，不声称完整生产系统等价"
        ),
    }


# ─────────────────────────── baseline 等价性回归护栏 ───────────────────────────


# 方法作用：BaselineModeRunner 与真实 search_knowledge baseline 分支逐案例对拍，
#          输出五项一致率指标（Top-1 / Top-5 排序 / Top-10 排序 / Top-20 集合 / 第一张候选表）。
# 修复后 BaselineModeRunner 直接调用真实 search_knowledge（零复刻），本对拍是接线回归护栏：
# 任何改变 runner 接线（top_k / 身份 / AppContext / store / Evidence 映射）的改动都会让一致率跌破 1.0。
# 对拍深度固定 BASELINE_EQUIVALENCE_TOP_K（独立于主评测 --k），原始顺序逐 ID 比较，禁止任何重排。
# Args: cases - 标注用例；results - baseline 模式逐案例结果（供对照的 runner 独立重跑）；
#       corpus - 评测语料；store - 评测向量库（复用主语料向量与真实嵌入后端）。
# Returns: 对拍指标字典（含边界声明）；baseline 未运行时返回 None。
async def compute_baseline_equivalence(
    cases: list[dict[str, Any]],
    results: dict[str, ModeRunResult],
    corpus: DatasetCorpus,
    store: DeterministicVectorStore,
) -> dict[str, Any] | None:
    from src.api.auth import use_identity_context
    from src.app_context import use_app_context
    from src.knowledge.retrieval import search_knowledge

    runner_results = [results.get(str(case.get("case_id", ""))) for case in cases]
    if not all(result is not None for result in runner_results):
        return None
    equivalence_stats = EmbeddingStats()
    equivalence_runner = BaselineModeRunner(
        corpus, store,
        top_k=BASELINE_EQUIVALENCE_TOP_K,
        embedding_stats=equivalence_stats,
        counters=ChannelCallCounters(),
    )
    equivalence_context = build_eval_app_context("baseline")
    top1_hits = 0
    top5_hits = 0
    top10_hits = 0
    top20_hits = 0
    first_table_hits = 0
    compared = 0
    for case, _runner_result in zip(cases, runner_results, strict=True):
        # Act：runner 侧独立重跑（对拍深度固定 20，与主评测 --k 解耦）。
        store.begin_request(RequestScope(query_cache={}, stats=equivalence_stats))
        runner_result = await equivalence_runner.run(case)
        # Act：真实侧直接调用真实 search_knowledge（独立请求作用域 + 同参同身份）。
        store.begin_request(RequestScope(query_cache={}, stats=equivalence_stats))
        with use_app_context(equivalence_context), use_identity_context(build_case_identity(case)):
            evidences = await search_knowledge(
                store,
                str(case.get("query", "")),
                datasource=str(case.get("datasource", "") or ""),
                top_k=BASELINE_EQUIVALENCE_TOP_K,
            )
        runner_ids = [doc_id for doc_id, _score in runner_result.ranking]
        real_ids = [str(item.source_id) for item in evidences]
        compared += 1
        top1_hits += int(runner_ids[:1] == real_ids[:1])
        top5_hits += int(runner_ids[:5] == real_ids[:5])
        top10_hits += int(runner_ids[:10] == real_ids[:10])
        top20_hits += int(set(runner_ids[:20]) == set(real_ids[:20]))

        # 方法作用：取候选序列中的第一张表（两侧均无表时视为一致）。
        def _first_table(ids: list[str]) -> str:
            for item_id in ids:
                document = corpus.document_by_id.get(item_id)
                if document is not None and document.resource_type == "table":
                    return item_id
            return ""

        first_table_hits += int(_first_table(runner_ids) == _first_table(real_ids))

    def _rate(hits: int) -> float:
        return round(hits / compared, 6) if compared else 0.0

    return {
        "method": (
            "BaselineModeRunner 直接调用真实 src.knowledge.retrieval.search_knowledge baseline 分支"
            "（零复刻）；本段为接线回归护栏，对拍 = runner 独立重跑 vs 真实 search_knowledge 直调，"
            "原始顺序逐 ID 比较（禁止重排）"
        ),
        "reference_top_k": BASELINE_EQUIVALENCE_TOP_K,
        "case_count": compared,
        "top1_agreement": _rate(top1_hits),
        "top5_order_agreement": _rate(top5_hits),
        "top10_order_agreement": _rate(top10_hits),
        "top20_set_agreement": _rate(top20_hits),
        "first_table_agreement": _rate(first_table_hits),
        "scope_note": (
            "本 baseline 等价性证明范围 = 知识检索阶段；Schema 筛选阶段的 baseline 行为"
            "（SchemaManager ≤30 表全量 / 语义搜索+词面+一跳 FK）未纳入本对拍"
            "（大规模变体使用真实 SchemaManager 筛选，见 large_corpus_metrics）。"
            "禁止声称完整生产系统等价"
        ),
    }


# ─────────────────────────── 顺序稳定性对比（程序自动生成） ───────────────────────────


# 方法作用：把当前运行与参考报告（不同 --shuffle-seed 的同配置运行）做逐模式核心指标对比，
#          结论写入当前报告 metadata 的 order_stability_check 段（全部由程序计算，禁止手工填数）。
# 对比口径：阶段一 metrics（排除 latency_ms 墙钟字段）、阶段二 prompt_injection、
#          baseline_equivalence 护栏、large_corpus_metrics；任何不一致都会显式列出。
# Args: current - 当前运行汇总字典；reference_path - 参考报告 JSON 路径。
# Returns: 顺序稳定性检查结果字典（写入报告 metadata）。
def _compare_order_stability(current: dict[str, Any], reference_path: Path) -> dict[str, Any]:
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    diffs: list[str] = []
    for mode, entry in current["modes"].items():
        reference_entry = (reference.get("modes") or {}).get(mode)
        if reference_entry is None:
            diffs.append(f"{mode}: 参考报告缺少该模式")
            continue
        if bool(entry.get("mode_skipped")) != bool(reference_entry.get("mode_skipped")):
            diffs.append(f"{mode}: mode_skipped 不一致（{entry.get('mode_skipped')} vs {reference_entry.get('mode_skipped')}）")
            continue
        if entry.get("mode_skipped"):
            continue
        left_metrics = dict(entry.get("metrics") or {})
        right_metrics = dict(reference_entry.get("metrics") or {})
        left_metrics.pop("latency_ms", None)
        right_metrics.pop("latency_ms", None)
        if left_metrics != right_metrics:
            diffs.append(f"{mode}: 阶段一指标不一致")
        if json.dumps(entry.get("prompt_injection"), sort_keys=True) != json.dumps(
            reference_entry.get("prompt_injection"), sort_keys=True,
        ):
            diffs.append(f"{mode}: 阶段二指标不一致")
        left_equivalence = entry.get("baseline_equivalence")
        right_equivalence = reference_entry.get("baseline_equivalence")
        if json.dumps(left_equivalence, sort_keys=True) != json.dumps(right_equivalence, sort_keys=True):
            diffs.append(f"{mode}: baseline_equivalence 护栏不一致")
    if json.dumps(current.get("large_corpus_metrics"), sort_keys=True) != json.dumps(
        reference.get("large_corpus_metrics"), sort_keys=True,
    ):
        diffs.append("large_corpus_metrics 不一致")
    stable = not diffs
    return {
        "method": "程序自动对比：当前运行 vs 参考报告逐模式核心指标（排除 latency_ms 墙钟字段）",
        "reference_report": str(reference_path),
        "reference_shuffle_seed": reference.get("shuffle_seed"),
        "current_shuffle_seed": current.get("shuffle_seed"),
        "mode_metric_stable": stable,
        "diffs": diffs,
        "conclusion": (
            "两种执行顺序下核心指标逐字段一致：检索指标与实验组执行顺序无关（组间零缓存污染）"
            if stable
            else "存在与执行顺序相关的指标差异，需排查组间隔离"
        ),
    }


# ─────────────────────────── 消融运行入口 ───────────────────────────


# 方法作用：逐案例归因（none / recall_miss / rank_error），供报告明细使用。
def _case_attribution(case: dict[str, Any], result: ModeRunResult, k: int) -> str:
    relevant = {str(value) for value in (case.get("relevant_tables") or [])}
    if not relevant:
        return "none"
    if not (relevant & set(result.retrieved_tables)):
        return "recall_miss"
    if not (relevant <= set(result.retrieved_tables[:k])):
        return "rank_error"
    return "none"


# 方法作用：聚合单模式的越权分类计数（五类候选逐类求和）。
def _sum_unauthorized_by_type(results: dict[str, ModeRunResult]) -> dict[str, int]:
    totals = {"table": 0, "column": 0, "knowledge": 0, "template": 0, "bridge_table": 0}
    for result in results.values():
        for key, value in result.unauthorized_by_type.items():
            totals[key] = totals.get(key, 0) + int(value)
    return totals


# 方法作用：生成 Markdown 评测报告（全部数值由程序计算，不含查询正文与知识正文）。
def _build_markdown_report(summary: dict[str, Any]) -> str:
    modes: dict[str, dict[str, Any]] = summary["modes"]
    lines: list[str] = []
    lines.append("# Hybrid RAG 检索消融评测报告（spec/62 §9，程序自动生成）")
    lines.append("")
    lines.append(f"- 数据集：{summary['dataset']}（version={summary['dataset_version']}，type={summary['dataset_type']}，{summary['case_count']} 条样本）")
    lines.append(f"- 截断 K={summary['k']}；Embedding 后端：{summary['embedding_backend']}（fake_embedding={summary['fake_embedding']}）")
    lines.append(f"- Embedding 说明：{summary['embedding_note']}")
    lines.append(f"- 通道与模块接线：{json.dumps(summary['channel_availability'], ensure_ascii=False)}")
    if summary.get("shuffle_seed") is not None:
        order = " → ".join(str(mode) for mode in summary.get("mode_execution_order", []))
        lines.append(f"- shuffle_seed={summary['shuffle_seed']}，实验组执行顺序：{order}")
    stability = summary.get("order_stability_check")
    if stability:
        diffs_text = json.dumps(stability["diffs"], ensure_ascii=False) if stability["diffs"] else "无"
        lines.append(
            f"- 顺序稳定性检查（{stability['method']}）：{stability['conclusion']}；"
            f"参考报告={stability['reference_report']}（seed={stability['reference_shuffle_seed']}），"
            f"stable={stability['mode_metric_stable']}，差异={diffs_text}"
        )
    lines.append("")
    lines.append("## 统计口径")
    lines.append("")
    lines.append("- 嵌入计数四口径分离：doc_encode_calls（文档预编码，语料准备，跨实验组共享）/ query_encode_calls（查询编码）/ request_reuse_hits（请求内复用）/ cross_request_cache_hits（跨请求缓存命中，评测中恒 0：每案例独立请求作用域，业务中存在持久缓存时大于 0）。")
    lines.append("- 每个实验组独立 EmbeddingStats 与查询向量缓存；冷启动（每组第一个案例 cold_start_latency_ms）与预热（warm P50/P95）分开统计。")
    lines.append("- 越权分类：表/知识/模板按 authorized_ids 等值判定；列按其所属表授权推导（数据集 authorized_ids 不含列 ID）；桥接表为图谱补全引入的新表单独计数。")
    lines.append("- 空相关集合的指标分母只计有标注样本（有效样本数见「每指标有效样本数」表）。")
    lines.append("- 与真实业务编排的固定差异：图谱种子只用融合表候选（真实业务叠加 _TABLE_LEXICAL_HINTS 词面种子，评测层不引入业务词典）；数据源方言由语料模板多数派推导；重排 top_n 取候选总数（真实默认 20）；RRF top_k 取融合候选总数（真实默认 50）；未启用 apply_type_quota 类型配额。")
    lines.append("")

    # 一、消融对照
    lines.append("## 一、消融对照（阶段一：检索候选）")
    lines.append("")
    lines.append("| 模式 | Table R@1 | Table R@3 | Table R@5 | Table R@10 | 完整召回@5 | 完整召回@10 | Column R@5 | Column R@10 | Knowledge R@10 | NDCG@10 | MRR@10 | Few-shot Hit | 越权率 | 桥接表命中 | 通道调用 d/b/e,rrf,graph,rerank,few_shot | miss/rank/join | 状态 |")
    lines.append("|" + "---|" * 18)
    for mode, entry in modes.items():
        if entry.get("mode_skipped"):
            lines.append(f"| {mode} | " + " - | " * 16 + "skipped |")
            continue
        metrics = entry["metrics"]
        extended = entry.get("extended_metrics", {})
        counters = entry.get("channel_call_counts", {})
        complete_recall = extended.get("table_complete_recall", {})
        complete5 = complete_recall.get("complete_recall@5", 0.0)
        complete10 = complete_recall.get("complete_recall@10", 0.0)
        valid_rate = extended.get("join_path_valid_rate", 0.0)
        bridge_hit = metrics.get("join_coverage", {}).get("bridge_table_hit_rate", 0.0)
        channel_text = (
            f"{counters.get('dense_calls', 0)}/{counters.get('bm25_calls', 0)}/{counters.get('exact_calls', 0)}"
            f",{counters.get('rrf_calls', 0)},{counters.get('graph_calls', 0)}"
            f",{counters.get('reranker_calls', 0)},{counters.get('few_shot_calls', 0)}"
        )
        lines.append(
            f"| {mode} "
            f"| {metrics['table_recall'].get('recall@1', 0.0):.4f} "
            f"| {metrics['table_recall'].get('recall@3', 0.0):.4f} "
            f"| {metrics['table_recall'].get('recall@5', 0.0):.4f} "
            f"| {metrics['table_recall'].get('recall@10', 0.0):.4f} "
            f"| {complete5:.4f} "
            f"| {complete10:.4f} "
            f"| {metrics['column_recall'].get('recall@5', 0.0):.4f} "
            f"| {metrics['column_recall'].get('recall@10', 0.0):.4f} "
            f"| {metrics['knowledge_recall_at_k']:.4f} "
            f"| {metrics['ndcg']:.4f} "
            f"| {metrics['mrr_at_k']:.4f} "
            f"| {metrics['few_shot_hit_rate']:.4f} "
            f"| {metrics['unauthorized_rate']:.4f} "
            f"| {bridge_hit:.4f} "
            f"| {channel_text} "
            f"| {metrics['recall_miss_count']}/{metrics['rank_error_count']}/{metrics['join_miss_count']} "
            f"| ok |"
        )
    lines.append("")
    lines.append(
        "每指标有效样本数（n）见「六、每指标有效样本数」与 JSON extended_metrics.metric_sample_sizes；"
        "Knowledge R@10 / MRR@10 / NDCG@10 的 K 与主截断 --k 一致。"
    )
    lines.append("")

    # 二、Embedding 统计
    lines.append("## 二、Embedding 统计（按实验组独立）")
    lines.append("")
    lines.append("| 模式 | query_encode_calls | request_reuse_hits | reuse_rate | cross_request_cache_hits | encode_time_ms | 冷启 P50/P95(warm) ms |")
    lines.append("|" + "---|" * 7)
    for mode, entry in modes.items():
        if entry.get("mode_skipped"):
            lines.append(f"| {mode} | - | - | - | - | - | skipped |")
            continue
        stats = entry.get("embedding_stats", {})
        latency = entry.get("latency_breakdown", {})
        warm = latency.get("warm", {})
        lines.append(
            f"| {mode} "
            f"| {stats.get('query_encode_calls', 0)} "
            f"| {stats.get('request_reuse_hits', 0)} "
            f"| {stats.get('reuse_rate', 'N/A')} "
            f"| {stats.get('cross_request_cache_hits', 0)} "
            f"| {stats.get('encode_time_ms', 0.0):.2f} "
            f"| {latency.get('cold_start_latency_ms', 0.0):.2f} / {warm.get('p50', 0.0):.2f} / {warm.get('p95', 0.0):.2f} |"
        )
    lines.append("")
    lines.append(f"全量文档预编码（doc_encode_calls，语料准备、跨组共享）：{summary['embedding_stats'].get('doc_encode_calls', 0)}")
    lines.append("")

    # 三、阶段二
    lines.append("## 三、阶段二：最终 Prompt 注入（真实 select_prompt_tables + select_context 链路）")
    lines.append("")
    lines.append("| 模式 | final_table_recall(n=) | final_column_recall(n=) | 桥接保留(n=) | JOIN 字段保留(n=) | 指标保留(n=) | FS 命中(n=) | 无关比例 | prompt_chars(估) | 融合→注入/裁剪 | few_shot_calls |")
    lines.append("|" + "---|" * 11)
    for mode, entry in modes.items():
        injection = entry.get("prompt_injection")
        if entry.get("mode_skipped") or not injection:
            lines.append(f"| {mode} | - | - | - | - | - | - | - | - | - | - |")
            continue
        trimming = injection["context_trimming"]
        lines.append(
            f"| {mode} "
            f"| {injection['final_table_recall']['value']:.4f} (n={injection['final_table_recall']['n']}) "
            f"| {injection['final_column_recall']['value']:.4f} (n={injection['final_column_recall']['n']}) "
            f"| {injection['bridge_table_retention']['value']:.4f} (n={injection['bridge_table_retention']['n']}) "
            f"| {injection['join_column_retention']['value']:.4f} (n={injection['join_column_retention']['n']}) "
            f"| {injection['metric_retention']['value']:.4f} (n={injection['metric_retention']['n']}) "
            f"| {injection['few_shot_hit_rate_prompt']['value']:.4f} (n={injection['few_shot_hit_rate_prompt']['n']}) "
            f"| {injection['irrelevant_context_ratio']['value']:.4f} "
            f"| {injection['prompt_chars_mean']:.0f} "
            f"| {trimming['fused_candidate_count']}→{trimming['injected_candidate_count']} (grounding 裁剪 {trimming['grounding_dropped_count']}，表裁剪 {trimming['pruned_table_count_total']}) "
            f"| {trimming['few_shot_calls']} |"
        )
    lines.append("")

    # 四、分组指标
    lines.append("## 四、分组指标（table_recall@5 / ndcg@10）")
    lines.append("")
    lines.append("| 模式 | 全量(n=) | 困难 hard(n=) | 跨表 join(n=) |")
    lines.append("|" + "---|" * 4)
    for mode, entry in modes.items():
        if entry.get("mode_skipped"):
            lines.append(f"| {mode} | - | - | - |")
            continue
        group_metrics = entry.get("extended_metrics", {}).get("group_metrics", {})
        cells = []
        for group_name in ("all", "hard", "cross_table"):
            group = group_metrics.get(group_name, {})
            cells.append(
                f"R@5={group.get('table_recall@5', 0.0):.4f} NDCG={group.get('ndcg@10', 0.0):.4f} (n={group.get('sample_count', 0)})"
            )
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    lines.append("")

    # 四点五、baseline 等价性回归护栏
    lines.append("## 四点五、baseline 等价性回归护栏（baseline runner vs 真实 search_knowledge）")
    lines.append("")
    baseline_equivalence = modes.get("baseline", {}).get("baseline_equivalence")
    if baseline_equivalence:
        lines.append(f"- 方法：{baseline_equivalence['method']}")
        lines.append(f"- 对拍深度={baseline_equivalence['reference_top_k']}，案例数={baseline_equivalence['case_count']}（全量，禁止抽样）")
        lines.append(
            f"- Top-1 一致率={baseline_equivalence['top1_agreement']:.4f}，Top-5 排序一致率={baseline_equivalence['top5_order_agreement']:.4f}，"
            f"Top-10 排序一致率={baseline_equivalence['top10_order_agreement']:.4f}，Top-20 集合一致率={baseline_equivalence['top20_set_agreement']:.4f}，"
            f"第一张候选表一致率={baseline_equivalence['first_table_agreement']:.4f}"
        )
        lines.append(f"- 评测边界：{baseline_equivalence['scope_note']}")
    elif "baseline" in modes:
        lines.append("- baseline 模式失败或被跳过，等价性护栏未产出。")
    else:
        lines.append("- 本运行未包含 baseline 模式。")
    lines.append("")

    # 五、大规模变体
    lines.append("## 五、大规模变体（扩展语料参与检索 + 真实 SchemaManager >30 表筛选）")
    lines.append("")
    large = summary.get("large_corpus_metrics")
    if large:
        lines.append(f"- 扰动语料：{large['misc_table_note']}；示例 ID：{json.dumps(large.get('misc_table_sample_ids', []), ensure_ascii=False)}")
        lines.append(
            f"- 表规模流转：初始（快照均值）={large['initial_tables_mean']:.2f} → 检索召回均值={large['retrieval_recalled_tables_mean']:.2f} "
            f"→ SchemaManager 筛选后均值={large['schema_filtered_tables_mean']:.2f} → 最终注入均值={large['final_injected_tables_mean']:.2f}"
        )
        lines.append(
            f"- 真实 Schema 筛选：模式={large['schema_filter_mode']}，触发 >30 表判定案例={large['schema_filter_triggered_case_count']}/{large['case_count']}，"
            f"hybrid 调用={large['schema_filter_hybrid_call_count']}（异常={large['schema_filter_hybrid_error_count']}，空命中回退全量={large['schema_filter_full_snapshot_return_count']}），"
            f"Schema JOIN 路径总数={large['schema_join_path_count']}"
        )
        lines.append(
            f"- 误删与归因：mis_dropped_tables={large['mis_dropped_tables_total']}（required={large['mis_dropped_required_tables_total']}，桥接={large['mis_dropped_bridge_tables_total']}），"
            f"JOIN 字段误删={large['join_columns_dropped_total']}；归因 {json.dumps(large['failure_attribution'], ensure_ascii=False)}"
        )
        lines.append(f"- 归因口径：{large['failure_attribution_note']}")
        lines.append(
            f"- 触发预算裁剪案例：{large['pruning_triggered_case_count']}/{large['case_count']}（平均注入 {large['mean_selected_tables']} 张表，裁剪 {large['mean_pruned_tables']} 张）"
        )
        lines.append(
            f"- final_table_recall={large['final_table_recall']:.4f}，final_column_recall={large['final_column_recall']:.4f}，"
            f"桥接保留={large['bridge_table_retention']:.4f}，JOIN 字段保留见 JSON"
        )
        lines.append(
            f"- 指标保留={large['metric_retention']:.4f}，FS 命中={large['few_shot_hit_rate_prompt']:.4f}，"
            f"无关比例={large['irrelevant_context_ratio']:.4f}，prompt_chars 均值={large['prompt_chars_mean']:.0f}"
        )
        lines.append(f"- 边界声明：{large['boundary_note']}")
        embed_stats = summary.get("large_corpus_embedding_stats")
        if embed_stats:
            lines.append(
                f"- 独立 Embedding 统计：query_encode={embed_stats.get('query_encode_calls', 0)}，"
                f"misc_doc_encode={embed_stats.get('misc_doc_encode_calls', 0)}，schema_doc_encode={embed_stats.get('schema_doc_encode_calls', 0)}（schema 文档 {embed_stats.get('schema_doc_count', 0)} 条）"
            )
    else:
        skip_reason = summary.get("large_corpus_skip_reason") or ""
        note = f"（跳过原因：{skip_reason}）" if skip_reason else ""
        lines.append(f"- 未启用（--large-corpus 开关关闭或无可用阶段二工件）{note}。")
    lines.append("")

    # 六、每指标有效样本数
    lines.append("## 六、每指标有效样本数（逐模式 n 值；JSON 见 extended_metrics.metric_sample_sizes）")
    lines.append("")
    for mode, entry in modes.items():
        if entry.get("mode_skipped"):
            lines.append(f"- {mode}：skipped（无样本统计）")
            continue
        sizes = entry.get("extended_metrics", {}).get("metric_sample_sizes", {})
        rendered = "，".join(f"{key}=n={value}" for key, value in sizes.items())
        lines.append(f"- {mode}：{rendered}")
    lines.append("")

    # 七、诚实披露
    lines.append("## 七、诚实披露与局限")
    lines.append("")
    lines.append("1. 全部使用确定性 Fake Embedding（fake_embedding=true）时，Dense 通道语义质量不代表真实嵌入下的表现；真实嵌入路径已预留（--real-embedding）。")
    lines.append("2. 图谱补全种子只用融合表候选；真实业务还会叠加 _TABLE_LEXICAL_HINTS 词面种子，本运行器不引入业务词典，多跳召回可能低于真实链路（大规模变体的 Schema 筛选阶段调用真实 SchemaManager，词面通道按生产行为生效）。")
    lines.append("3. 数据源方言由语料 SQL 模板多数派推导（并列取字典序最小），Few-shot 方言过滤受此近似影响，非相关方言模板不会注入。")
    lines.append("4. 重排 top_n 取候选总数、RRF top_k 不截断、未启用 apply_type_quota：阶段一指标基于完整候选集合，与真实业务默认配置存在编排差异（见统计口径）。")
    lines.append("5. prompt_chars 为 len() 估算值（Schema 渲染 + grounding 候选成本 + 枚举 JSON），不含指令模板与提示词框架。")
    lines.append("6. 大规模变体干扰表由语料派生（中性命名 extra_table_*，描述与注释为空），已纳入检索语料与 Schema 快照并真实参与各通道与 SchemaManager 筛选竞争；其命名/列名未针对评测查询做任何特殊设计。")
    lines.append("7. baseline 等价性证明范围 = 知识检索阶段（runner 零复刻直调真实 search_knowledge）；Schema 筛选阶段的 baseline 行为未纳入对拍；完整生产编排（Schema 缓存/内省来源等）未模拟，不声称完整生产系统等价。")
    lines.append("8. 阶段一（检索候选）与阶段二（Prompt 注入）独立统计，样本口径不同，指标不可直接比较（见 stage_scope_note）。")
    stale_total = sum(
        int(entry["metrics"].get("stale_leak_count", 0))
        for entry in modes.values() if not entry.get("mode_skipped")
    )
    if stale_total:
        lines.append(f"7. stale_leak_count 合计={stale_total}：过期知识仍被召回——语料为静态快照，未模拟删除/更新事件的索引失效，属遗留改进项。")
    unauthorized_totals = {
        key: sum(int(entry.get("extended_metrics", {}).get("unauthorized_by_type", {}).get(key, 0)) for entry in modes.values() if not entry.get("mode_skipped"))
        for key in ("table", "column", "knowledge", "template", "bridge_table")
    }
    lines.append(
        f"9. 越权分类合计（全模式）：{json.dumps(unauthorized_totals, ensure_ascii=False)}"
        + ("——全部为 0，红线达标。" if all(value == 0 for value in unauthorized_totals.values()) else "——存在非零项，需排查！")
    )
    lines.append("")
    lines.append("## 八、重复运行方式")
    lines.append("")
    lines.append("```bash")
    lines.append("# 正式评测（7 模式全量 + 组顺序随机化 + 大规模变体）")
    lines.append("python -m tests.evaluators.hybrid_rag_eval --dataset tests/evaluators/rag_dataset.json \\")
    lines.append("    --modes baseline,dense_only,bm25_only,hybrid_rrf,hybrid_rrf_graph,hybrid_rrf_graph_rerank,full \\")
    lines.append("    --k 10 --output docs/eval/hybrid_rag_report.json --shuffle-seed 42 --large-corpus")
    lines.append("")
    lines.append("# 调参集（验证权重/参数用，禁止用于报告最终数值）")
    lines.append("python -m tests.evaluators.hybrid_rag_eval --dataset tests/evaluators/rag_dataset_tuning.json \\")
    lines.append("    --modes hybrid_rrf_graph,hybrid_rrf_graph_rerank,full --k 10 --output docs/eval/hybrid_rag_tuning_report.json")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


# 方法作用：执行消融评测主流程（加载语料 → 逐模式运行 → 汇总指标 → 落盘报告）。
# Args: dataset_path - 数据集 JSON 路径；modes - 模式列表；k - 主截断位置；
#       output - 报告输出路径（目录不存在则创建）；quick - 仅跑前 20 条案例；
#       real_embedding - 可选本地 ONNX 模型路径（不存在时回退确定性嵌入）；
#       shuffle_seed - 随机化实验组执行顺序的种子（None 保持 CLI 顺序）；
#       large_corpus - 是否附加大规模变体（>30 表）阶段二指标。
# Returns: 汇总报告字典（含 modes / embedding_stats / markdown_summary）。
async def run_ablation(
    dataset_path: str | Path,
    modes: list[str],
    *,
    k: int = 10,
    output: str | Path = DEFAULT_OUTPUT,
    quick: bool = False,
    real_embedding: str = "",
    shuffle_seed: int | None = None,
    large_corpus: bool = False,
    order_stability_ref: str | Path | None = None,
) -> dict[str, Any]:
    dataset_file = Path(dataset_path)
    dataset = json.loads(dataset_file.read_text(encoding="utf-8"))
    problems = validate_rag_dataset(
        dataset,
        min_cases=10,
        max_cases=None,
        require_category_coverage=False,
    )
    for problem in problems:
        logger.warning("评测数据集校验告警", problem=problem)
    corpus = DatasetCorpus(dataset)
    cases = list(dataset.get("cases") or [])
    if quick:
        cases = cases[:QUICK_CASE_LIMIT]
    # 语料准备：文档预编码一次（doc_encode_calls），跨实验组共享，与查询编码分开统计。
    corpus_stats = EmbeddingStats()
    embedder = OnnxDenseEmbedder(real_embedding) if real_embedding else None
    store = DeterministicVectorStore(corpus.documents, corpus_stats, embedder=embedder)
    bm25 = Bm25Channel(corpus)
    exact = ExactChannel(corpus)
    schema_graphs = build_schema_graphs(corpus)
    enum_dictionary = build_enum_dictionary(corpus)
    dialects = derive_dialects(corpus)
    few_shot_retriever = _few_shot_retriever.FewShotRetriever(
        FewShotConfig(max_examples=FEWSHOT_MAX_EXAMPLES),
        memory_store=DatasetMemoryStoreStub(corpus),
    )
    if not exact.available:
        logger.info("Exact 通道不可用", reason=exact.error)
    # 预热阶段二真实筛选路径与真实授权过滤的模块导入（首案例冷启动延迟只计检索成本，不含导入）。
    _get_generate_sql_module()
    build_case_filter_groups({"datasource": "", "tenant_id": 1, "user_id": 1})
    channel_availability: dict[str, str] = {
        "bm25": "available" if bm25.available else bm25.error,
        "exact": "available" if exact.available else exact.error,
        "rank_fusion": "src.knowledge.rank_fusion",
        "schema_graph": "src.knowledge.schema_graph",
        "context_assembler": "src.knowledge.context_assembler",
        "few_shot_retriever": "src.knowledge.few_shot_retriever",
        "reranker": "src.knowledge.reranker:LightweightCandidateReranker",
        "prompt_table_selection": "src.graph.nodes.generate_sql:select_prompt_tables",
        "prompt_protections": "src.graph.nodes.generate_sql:_join_path_protections",
    }

    # 实验组执行顺序：--shuffle-seed 随机化（同 seed 顺序一致；顺序不同指标应一致）。
    mode_order = [mode for mode in modes if mode]
    unknown = [mode for mode in mode_order if mode not in SUPPORTED_MODES]
    if unknown:
        raise ValueError(f"未知消融模式：{unknown}，可选：{SUPPORTED_MODES}")
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(mode_order)

    mode_entries: dict[str, dict[str, Any]] = {}
    results_by_mode: dict[str, dict[str, ModeRunResult]] = {}
    for mode in mode_order:
        group_stats = EmbeddingStats()
        counters = ChannelCallCounters()
        runner, skip_reason = build_mode_runner(
            mode,
            corpus=corpus, store=store, bm25=bm25, exact=exact,
            top_k=k, embedding_stats=group_stats, counters=counters,
            schema_graphs=schema_graphs, few_shot_retriever=few_shot_retriever,
            enum_dictionary=enum_dictionary, dialects=dialects,
        )
        if runner is None:
            logger.info("消融模式跳过", mode=mode, reason=skip_reason)
            mode_entries[mode] = {
                "mode": mode, "mode_skipped": True, "skip_reason": skip_reason,
                "metrics": None, "case_details": [],
            }
            continue
        wall_start = time.perf_counter()
        results: dict[str, ModeRunResult] = {}
        error_message = ""
        for case in cases:
            # 每案例独立请求作用域：查询向量缓存与统计随请求结束即弃（跨请求缓存命中恒 0）。
            store.begin_request(RequestScope(query_cache={}, stats=group_stats))
            try:
                results[str(case.get("case_id", ""))] = await runner.run(case)
            except Exception as exc:  # noqa: BLE001 - 单模式失败不阻断其他模式（显式记录，无静默回退）
                logger.error("消融模式运行失败", mode=mode, error=str(exc), exc_info=True)
                error_message = f"运行失败：{exc}"
                break
        if error_message:
            mode_entries[mode] = {
                "mode": mode, "mode_skipped": True, "skip_reason": error_message,
                "metrics": None, "case_details": [],
            }
            continue
        report = evaluate_hybrid_cases(
            mode, cases, {case_id: item.to_metric_dict() for case_id, item in results.items()},
            k=k, stale_ids=corpus.stale_knowledge_ids,
        )
        tables_by_case = {case_id: item.retrieved_tables for case_id, item in results.items()}
        relation_index, _columns = build_relation_index(corpus)
        paths_with_edges = 0
        valid_paths = 0
        for result in results.values():
            for path_dict in result.join_paths:
                if path_dict.get("edges"):
                    paths_with_edges += 1
                    if validate_join_path_edges(path_dict, relation_index, _columns):
                        valid_paths += 1
        extended_metrics = {
            "table_complete_recall": evaluate_table_complete_recall(cases, tables_by_case, ks=(5, 10)),
            "join_path_valid_rate": round(valid_paths / paths_with_edges, 6) if paths_with_edges else 0.0,
            "join_path_with_edges_count": paths_with_edges,
            "unauthorized_by_type": _sum_unauthorized_by_type(results),
            "metric_sample_sizes": compute_metric_sample_sizes(cases, paths_with_edges),
            "group_metrics": compute_group_metrics(cases, tables_by_case),
        }
        prompt_injection = aggregate_prompt_injection(cases, results, corpus, counters.few_shot_calls)
        prompt_injection_note = ""
        if mode == "baseline":
            # baseline（真实 search_knowledge 直调）不含 Schema 组装链路（阶段一候选集合即输出），阶段二显式标注不适用。
            prompt_injection = None
            prompt_injection_note = "baseline 为真实 search_knowledge 直调（无 Schema 组装链路），阶段二不适用"
        latencies = [results[str(case.get("case_id"))].latency_ms for case in cases if str(case.get("case_id")) in results]
        warm_latencies = latencies[1:] if latencies else []
        latency_breakdown = {
            "cold_start_latency_ms": round(latencies[0], 4) if latencies else 0.0,
            "warm": {
                "p50": round(compute_latency_percentiles(warm_latencies)["p50"], 4),
                "p95": round(compute_latency_percentiles(warm_latencies)["p95"], 4),
                "mean": round(compute_latency_percentiles(warm_latencies)["mean"], 4),
            },
            "warm_sample_count": len(warm_latencies),
        }
        case_details = []
        forbidden_hits = 0
        for case in cases:
            run_result = results.get(str(case.get("case_id")))
            if run_result is None:
                continue
            forbidden = {str(value) for value in (case.get("forbidden_ids") or [])}
            forbidden_hit = sum(
                1 for doc_id in run_result.retrieved_tables + run_result.retrieved_knowledge_ids
                + run_result.retrieved_template_ids
                if doc_id in forbidden
            )
            forbidden_hits += forbidden_hit
            detail: dict[str, Any] = {
                "case_id": case.get("case_id"),
                "difficulty": case.get("difficulty"),
                "category": case.get("category"),
                "attribution": _case_attribution(case, run_result, k),
                "forbidden_hits": forbidden_hit,
                "latency_ms": run_result.latency_ms,
            }
            if run_result.stage_two is not None:
                detail["prompt_table_count"] = len(run_result.stage_two["prompt_tables"])
                detail["injected_entry_count"] = len(run_result.stage_two["injected_entries"])
            case_details.append(detail)
        mode_entries[mode] = {
            "mode": mode,
            "mode_skipped": False,
            "skip_reason": "",
            "metrics": report.to_dict(),
            "extended_metrics": extended_metrics,
            "prompt_injection": prompt_injection,
            "prompt_injection_note": prompt_injection_note,
            "channel_call_counts": counters.to_dict(),
            "embedding_stats": {
                **group_stats.to_dict(),
                "reuse_rate": group_stats.reuse_rate(),
                "note": "doc_encode_calls 恒为 0：文档预编码在语料准备阶段完成并跨实验组共享（见顶层 embedding_stats）",
            },
            "latency_breakdown": latency_breakdown,
            "wall_time_s": round(time.perf_counter() - wall_start, 4),
            "forbidden_hit_count": forbidden_hits,
            "case_details": case_details,
        }
        results_by_mode[mode] = results

    # baseline 等价性回归护栏：runner 独立重跑 vs 真实 search_knowledge 直调（五项一致率）。
    baseline_entry = mode_entries.get("baseline")
    if baseline_entry is not None and not baseline_entry.get("mode_skipped"):
        baseline_entry["baseline_equivalence"] = await compute_baseline_equivalence(
            cases, results_by_mode["baseline"], corpus, store,
        )

    # 大规模变体（扩展语料 + 真实 SchemaManager 筛选）：优先选 full，其次
    # hybrid_rrf_graph_rerank / hybrid_rrf_graph（需阶段二工件；baseline 不适用）。
    large_corpus_metrics: dict[str, Any] | None = None
    large_corpus_embedding_stats: dict[str, Any] | None = None
    large_corpus_skip_reason = ""
    if large_corpus:
        preferred = [mode for mode in ("full", "hybrid_rrf_graph_rerank", "hybrid_rrf_graph") if mode in mode_entries and not mode_entries[mode].get("mode_skipped")]
        chosen = preferred[0] if preferred else next(
            (mode for mode, entry in mode_entries.items() if not entry.get("mode_skipped")), None,
        )
        if chosen is None:
            large_corpus_skip_reason = "无可用消融模式（全部失败或跳过）"
        else:
            # 扩展语料：干扰表在 DatasetCorpus 层面纳入（IndexedDocument 参与各通道检索竞争）。
            misc_tables = build_large_corpus_tables(corpus)
            extended_corpus = DatasetCorpus(dataset, extra_tables=misc_tables)
            misc_encode_stats = EmbeddingStats()
            store.extend(
                [document for document in extended_corpus.documents if document.doc_id not in corpus.document_by_id],
                stats=misc_encode_stats,
            )
            large_stats = EmbeddingStats()
            extended_enum_dictionary = build_enum_dictionary(extended_corpus)
            runner_large, skip_reason = build_mode_runner(
                chosen,
                corpus=extended_corpus, store=store,
                bm25=Bm25Channel(extended_corpus), exact=ExactChannel(extended_corpus),
                top_k=k, embedding_stats=large_stats, counters=ChannelCallCounters(),
                schema_graphs=build_schema_graphs(extended_corpus),
                few_shot_retriever=_few_shot_retriever.FewShotRetriever(
                    FewShotConfig(max_examples=FEWSHOT_MAX_EXAMPLES),
                    memory_store=DatasetMemoryStoreStub(extended_corpus),
                ),
                enum_dictionary=extended_enum_dictionary,
                dialects=dialects,
            )
            if runner_large is None:
                large_corpus_skip_reason = skip_reason
            else:
                large_results: dict[str, ModeRunResult] = {}
                large_error = ""
                for case in cases:
                    store.begin_request(RequestScope(query_cache={}, stats=large_stats))
                    try:
                        large_results[str(case.get("case_id", ""))] = await runner_large.run(case)
                    except Exception as exc:  # noqa: BLE001 - 大规模变体失败显式记录，不静默跳过
                        logger.error("大规模变体运行失败", mode=chosen, error=str(exc), exc_info=True)
                        large_error = f"大规模变体运行失败：{exc}"
                        break
                if large_error:
                    large_corpus_skip_reason = large_error
                else:
                    # Schema 筛选阶段：真实 SchemaManager._filter_relevant_tables（>30 表判定 + hybrid 筛选）。
                    tenants = {int(case.get("tenant_id", 1) or 1) for case in cases}
                    schema_doc_stats = EmbeddingStats()
                    schema_store, schema_doc_count = build_schema_vector_store(
                        extended_corpus, tenants, embedder=embedder, stats=schema_doc_stats,
                    )
                    schema_query_stats = EmbeddingStats()
                    schema_manager, schema_probe = build_instrumented_schema_manager()
                    large_corpus_metrics = await compute_large_corpus_metrics(
                        cases, large_results, extended_corpus, dialects,
                        extended_enum_dictionary,
                        schema_store=schema_store,
                        schema_stats=schema_query_stats,
                        schema_app_context=build_eval_app_context(chosen),
                        schema_manager=schema_manager,
                        schema_probe=schema_probe,
                        mode=chosen,
                    )
                    large_corpus_embedding_stats = {
                        **large_stats.to_dict(),
                        "misc_doc_encode_calls": misc_encode_stats.doc_encode_calls,
                        "schema_doc_encode_calls": schema_doc_stats.doc_encode_calls,
                        "schema_doc_count": schema_doc_count,
                        "schema_query_encode_calls": schema_query_stats.query_encode_calls,
                        "schema_request_reuse_hits": schema_query_stats.request_reuse_hits,
                        "note": (
                            "大规模变体重跑（扩展语料）与 Schema 筛选阶段独立统计，"
                            "与主消融各实验组互不混淆；misc/schema 文档预编码属语料准备"
                        ),
                    }
    if large_corpus_skip_reason:
        logger.info("大规模变体跳过", reason=large_corpus_skip_reason)

    summary: dict[str, Any] = {
        "dataset": str(dataset_file),
        "dataset_version": str(dataset.get("version", "")),
        "dataset_type": str(dataset.get("dataset_type", "")),
        "case_count": len(cases),
        "k": k,
        "fake_embedding": not (embedder is not None and embedder.enabled),
        "embedding_backend": "onnx" if (embedder is not None and embedder.enabled) else "deterministic",
        "embedding_note": (embedder.disable_reason if embedder is not None else "未提供真实嵌入路径，使用确定性 Fake Embedding"),
        "embedding_model_metadata": (
            embedder.metadata() if embedder is not None and embedder.enabled else {}
        ),
        "embedding_stats": {
            **corpus_stats.to_dict(),
            "note": "doc_encode_calls 为语料准备阶段的文档预编码（跨实验组共享）；查询编码按实验组统计见 modes.*.embedding_stats",
        },
        "channel_availability": channel_availability,
        "shuffle_seed": shuffle_seed,
        "mode_execution_order": mode_order,
        "stage_scope_note": (
            "阶段一（检索候选）与阶段二（Prompt 注入）独立统计：阶段一候选集合 = 完整有序召回列表"
            "（全部模式）；阶段二 = 最终 Prompt 注入（仅 hybrid 系模式有阶段二工件，baseline 不适用；"
            "final/recall 类指标分母只计有标注样本，n 见各字段与 extended_metrics.metric_sample_sizes）。"
            "两阶段样本集合与口径不同，指标不可直接比较"
        ),
        "large_corpus_metrics": large_corpus_metrics,
        "large_corpus_embedding_stats": large_corpus_embedding_stats,
        "large_corpus_skip_reason": large_corpus_skip_reason,
        "modes": mode_entries,
    }
    summary["markdown_summary"] = _build_markdown_report(summary)
    if order_stability_ref:
        # 顺序稳定性检查：与参考报告逐模式对比核心指标，结论由程序写入 metadata（禁止手工填数）。
        summary["order_stability_check"] = _compare_order_stability(summary, Path(order_stability_ref))
        summary["markdown_summary"] = _build_markdown_report(summary)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # 同步生成 Markdown 报告（全部输出路径通用，程序自动生成，禁止手工填数）。
    output_path.with_suffix(".md").write_text(summary["markdown_summary"], encoding="utf-8")
    logger.info(
        "消融评测完成",
        modes=len(mode_order),
        case_count=len(cases),
        output=str(output_path),
    )
    return summary


# 方法作用：打印模式对照摘要表（仅指标与计数，不含查询正文）。
def _print_summary(summary: dict[str, Any]) -> None:
    print(summary["markdown_summary"])
    print(
        f"dataset={summary['dataset']} version={summary['dataset_version']} "
        f"cases={summary['case_count']} k={summary['k']} "
        f"fake_embedding={summary['fake_embedding']} "
        f"shuffle_seed={summary.get('shuffle_seed')}"
    )
    for mode, entry in summary["modes"].items():
        if entry.get("mode_skipped"):
            print(f"[mode_skipped] {mode}: {entry.get('skip_reason', '')}")
        else:
            metrics = entry["metrics"]
            counters = entry.get("channel_call_counts", {})
            print(
                f"[ok] {mode}: table_recall@5={metrics['table_recall'].get('recall@5', 0.0):.4f} "
                f"ndcg@{metrics['ndcg_k']}={metrics['ndcg']:.4f} "
                f"unauthorized_rate={metrics['unauthorized_rate']:.4f} "
                f"channels={counters}"
            )


# 方法作用：命令行入口（python -m tests.evaluators.hybrid_rag_eval）。
def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid RAG 检索消融评测运行器")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="评测数据集 JSON 路径")
    parser.add_argument("--modes", default=DEFAULT_MODES, help="逗号分隔的消融模式列表")
    parser.add_argument("--k", type=int, default=10, help="主截断位置 K")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="报告输出 JSON 路径")
    parser.add_argument("--quick", action="store_true", help="仅运行前 20 条案例（冒烟）")
    parser.add_argument("--real-embedding", default="", help="本地 ONNX 模型路径（不存在时回退确定性嵌入）")
    parser.add_argument("--shuffle-seed", type=int, default=None, help="随机化实验组执行顺序的种子（验证指标与顺序无关）")
    parser.add_argument("--large-corpus", action="store_true", help="附加大规模变体（>30 表）阶段二指标")
    parser.add_argument(
        "--order-stability-ref", default="",
        help="参考报告 JSON 路径（不同 shuffle-seed 的同配置运行）：程序逐模式比对核心指标并把结论写入本报告 metadata",
    )
    args = parser.parse_args()
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    if args.k <= 0:
        parser.error("--k 必须大于零")
    summary = asyncio.run(run_ablation(
        args.dataset, modes,
        k=args.k, output=args.output, quick=args.quick,
        real_embedding=args.real_embedding,
        shuffle_seed=args.shuffle_seed,
        large_corpus=args.large_corpus,
        order_stability_ref=args.order_stability_ref or None,
    ))
    _print_summary(summary)
    ran = [mode for mode, entry in summary["modes"].items() if not entry.get("mode_skipped")]
    return 0 if ran else 1


if __name__ == "__main__":
    raise SystemExit(main())
