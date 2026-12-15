"""Schema 数据结构 — 表结构、字段信息、关系图谱的统一定义。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ColumnInfo:
    """字段信息。"""

    name: str
    type: str
    comment: str = ""
    is_nullable: bool = True
    is_primary_key: bool = False
    is_indexed: bool = False  # 主键/唯一/普通索引
    enum_values: list[str] = field(default_factory=list)
    # 文本列的值格式（内省采样识别），如 "YYYY-MM-DD"、"YYYY-MM-DD HH24:MI:SS"。
    # 仅对「类型是字符串族但存日期文本」的列填充：提示模型 TO_DATE 的格式串
    # 必须与值严格匹配，否则报 ORA-01830/01840。
    value_format: str = ""


@dataclass
class TableRelation:
    """表关系。

    语义：本表（持有该关系的 TableSchema）通过 join_key 引用 target_table。

    Hybrid RAG 扩展字段（spec/62 §5，全部带默认值，旧数据构造点零破坏）：
    - target_column: 被引用表一侧的列名。为空串表示旧数据只有 join_key 单列，
      回退语义：只能假设目标列与 join_key 同名或为目标表主键，不得当准确值使用；
    - source: 边证据来源，foreign_key（真实外键）> business_relation（业务关系）
      > name_inference（同名推断，confidence 必须 <= 0.4）；
    - confidence: 边置信度 0.0~1.0，参与 JOIN 路径得分计算。
    """

    target_table: str
    join_key: str
    relation_type: str  # "many_to_one" | "one_to_one" | "one_to_many"
    target_column: str = ""
    source: str = "foreign_key"
    confidence: float = 1.0


@dataclass
class TableSchema:
    """表结构。"""

    name: str
    description: str = ""
    columns: list[ColumnInfo] = field(default_factory=list)
    relations: list[TableRelation] = field(default_factory=list)
    row_count_estimate: int = 0
    partition_key: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class SchemaSnapshot:
    """检索结果统一封装 — 无论知识来自文档还是自动拉取，格式一致。"""

    tables: list[TableSchema] = field(default_factory=list)
    field_semantics: list[dict] = field(default_factory=list)
    business_rules: list[dict] = field(default_factory=list)
    sql_templates: list[dict] = field(default_factory=list)

    def merge(self, other: "SchemaSnapshot") -> "SchemaSnapshot":
        """合并另一个 SchemaSnapshot。同名表以合并 columns，后者优先。"""
        existing_names = {t.name for t in self.tables}
        for table in other.tables:
            if table.name not in existing_names:
                self.tables.append(table)
            else:
                target = next(t for t in self.tables if t.name == table.name)
                existing_cols = {c.name for c in target.columns}
                for col in table.columns:
                    if col.name not in existing_cols:
                        target.columns.append(col)
                target.relations.extend(table.relations)
                if table.description and not target.description:
                    target.description = table.description
                if table.row_count_estimate and not target.row_count_estimate:
                    target.row_count_estimate = table.row_count_estimate
        self.field_semantics.extend(other.field_semantics)
        self.business_rules.extend(other.business_rules)
        self.sql_templates.extend(other.sql_templates)
        return self

    def to_prompt_text(self) -> str:
        """格式化为 LLM Prompt 可用的 Markdown 文本。"""
        sections: list[str] = []

        if self.tables:
            sections.append("## 数据库表结构\n")
            for t in self.tables:
                sections.append(f"### {t.name}")
                if t.description:
                    sections.append(f"{t.description}\n")
                if t.row_count_estimate:
                    sections.append(f"估算行数: {t.row_count_estimate:,}")
                sections.append("| 字段 | 类型 | 说明 |")
                sections.append("|------|------|------|")
                for c in t.columns:
                    pk = " PK" if c.is_primary_key else ""
                    nullable = "" if c.is_nullable else " NOT NULL"
                    # 值格式前置到说明列：文本日期列的格式串不匹配会直接报
                    # ORA-01830/01840，必须让模型在 schema 里看到（schema 每次
                    # 都进 Prompt，不像知识文档依赖检索命中）。
                    format_note = f"值格式 {c.value_format}；" if c.value_format else ""
                    sections.append(
                        f"| {c.name}{pk} | {c.type}{nullable} | {format_note}{c.comment} |"
                    )
                if t.relations:
                    sections.append("\n**关联**:")
                    for r in t.relations:
                        sections.append(
                            f"- {r.relation_type} → {r.target_table} ON {r.join_key}"
                        )
                sections.append("")

        if self.field_semantics:
            sections.append("## 关键字段说明")
            for fs in self.field_semantics:
                sections.append(f"- {fs.get('content', '')}")
            sections.append("")

        if self.business_rules:
            sections.append("## 业务规则与指标口径")
            for br in self.business_rules:
                sections.append(f"- {br.get('content', '')}")
            sections.append("")

        if self.sql_templates:
            sections.append("## 相似问题参考")
            for tpl in self.sql_templates:
                sections.append(f"- 问题: {tpl.get('content', '')}")
                if sql := tpl.get("sql"):
                    sections.append(f"  SQL: {sql}")
            sections.append("")

        return "\n".join(sections)
