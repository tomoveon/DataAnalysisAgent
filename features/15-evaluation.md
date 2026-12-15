# 15. 评估与质量保障

## 15. 评估与质量保障 `[P1:2 P2:4]`

| # | 功能 | 文件 | 描述 | 状态 |
|---|------|------|------|------|
| 15.1 | NL2SQL 标注数据集 | `tests/fixtures/nl2sql_benchmark.json` | 12 条 question/tables/expected_sql/expected_analysis/dialect 固定样本 | 单测完成 |
| 15.2 | SQL 正确性 evaluator | `tests/evaluators/sql_correctness.py` | sqlglot AST 规范化后比对并返回离线评分明细 | 单测完成 |
| 15.3 | SQL 安全拦截 evaluator | `tests/evaluators/sql_security.py` | 12 类危险 SQL 的 100% 拦截率评测 | 单测完成 |
| 15.4 | LangSmith aevaluate 集成 | `tests/evaluators/run_eval.py` | 批量回归测试，LangSmith Dataset 驱动 | 单测完成 |
| 15.5 | Schema 检索命中率评估 | `tests/evaluators/schema_recall.py` | Top-5 召回率测量 | 单测完成 |
| 15.6 | CI 自动化测试 | `.github/workflows/test.yml` | GitHub Actions: 单元测试 + 集成测试 + 评估 | 单测完成 |
| 15.7 | 全链路离线评测集 | `tests/fixtures/graph_benchmark.json`、`tests/evaluators/graph_regression.py` | 路由、SQL、安全、分析产物和失败语义固定回归 | 单测完成 |
| 15.8 | 真实多数据源验收 | `tests/test_graph/test_live_multi_source.py` | 本地真实连接器验收 + 显式环境开关的外部数据源验收 | 集成测试完成 |
| 15.9 | Hybrid RAG 评测数据集 | `tests/evaluators/rag_dataset.json` | ≥60 条固定标注样本（表/列/JOIN/知识/模板/权限/难度/类别），调参与评测分离 | 单测完成 | P1 |
| 15.10 | 检索指标扩展 | `src/knowledge/retrieval_eval.py` | Table/Column Recall@K、NDCG@K、Join Path Coverage、Few-shot Hit Rate、越权率、Token 与延迟统计 | 单测完成 | P1 |
| 15.11 | 消融实验运行器 | `tests/evaluators/hybrid_rag_eval.py` | A~G 消融组对比（baseline/dense/bm25/RRF/+graph/+rerank/+few-shot），可重复运行并输出脱敏报告 | 集成测试完成 | P1 |

---

### 模块收尾

模块功能点共 11 项，已完成 11 项，待开发 0 项。当前模块无待开发项。

遗留改进（不阻塞验收，见 docs/eval/hybrid_rag_report.md §六）：
- 真实本地嵌入模型下的评测复核（`--real-embedding`，模型就绪即跑）
- Cross-Encoder 真实推理评测（sentence-transformers extra 安装后接入）
- stale 知识删除/更新事件的索引失效评测闭环（运行器静态语料未模拟删除事件）

---
