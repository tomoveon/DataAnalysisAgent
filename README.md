# DataAnalysisAgent · Hybrid RAG 增强版

基于 LangGraph 的 LLM 数据分析智能体。用自然语言提问，自动完成 **意图识别 → Schema 检索 → SQL 生成 → 安全校验 → 查询执行 → 数据洞察 → 图表渲染** 全流程。项目同时提供 FastAPI、SSE 流式协议和 React 管理界面，可从内置 SQLite 演示库起步，再切换到企业数据库与多租户部署。

本仓库基于 [linFeng185/DataAnalysisAgent](https://github.com/linFeng185/DataAnalysisAgent) 的 [`d226d55`](https://github.com/linFeng185/DataAnalysisAgent/commit/d226d558cfeb7529b953e032b3c7ee8fd96940d1) 进行二次开发。感谢原作者及贡献者提供的 LangGraph 分析流程、多数据库连接器、SQL 安全校验、知识库和前端界面。

## 本版本的主要改进

我在上游已有的向量检索、关键词匹配和一跳外键扩展基础上，重点改进了 **Text-to-SQL 的检索与上下文组装**。

例如，用户问“各部门上个月的销售额是多少？”。如果检索只找到了部门表和订单表，模型仍然缺少两者的关联依据。当数据库声明了 `departments → employees → orders` 这条外键路径时，本版本可以补回中间的员工表，并在裁剪提示词时优先保留关联字段。

| 改进 | 具体实现 |
| --- | --- |
| [多路检索与排序](src/knowledge/hybrid_retriever.py) | 并行执行 BM25、向量检索和精确匹配，用倒数排名融合（RRF）合并候选，再按配置重排。分词支持中文业务术语和 `snake_case`、`camelCase` 标识符。 |
| [多表关联](src/knowledge/schema_graph.py) | 根据外键构建 Schema 图，通过有界广度优先搜索补全桥接表和 JOIN 字段，默认最多搜索 3 跳。 |
| [历史 SQL 示例](src/knowledge/few_shot_retriever.py)与[上下文组装](src/knowledge/context_assembler.py) | 按数据源、方言和表结构筛选历史示例，对 SQL 做结构去重和字面量脱敏，结合提示词预算筛选业务知识与枚举值。 |
| [请求级缓存](src/memory/embedding_cache.py)与[索引更新](src/knowledge/bm25_retriever.py) | 普通聊天和 SSE 请求内的并发检索共享相同查询的向量计算。BM25 索引通过内容指纹识别字段和文档变化。 |
| [检索评测](tests/evaluators/hybrid_rag_eval.py) | 建立 71 条标注样本和 7 组消融实验，分别检查检索排名、桥接表保留情况和提示词中的字段覆盖。 |

**启用方式**　默认使用上游检索策略 `baseline`。完成下方配置后，将 `config/app.yaml` 中的 `retrieval_mode` 改为 `full` 并重启后端，即可启用完整流程。切回 `baseline` 可恢复原检索策略。

[设计说明](spec/62-hybrid-retrieval.md) · [配置示例](config/app.example.yaml) · [本地 ONNX 模型评测报告](docs/eval/hybrid_rag_real_embedding_report.md)

评测使用本地 `all-MiniLM-L6-v2` 和轻量规则重排。基线先截断混合候选，其他实验组按资源类型分别计算召回率，候选数量有差异。这些指标衡量离线检索效果，不能直接推算 SQL 执行准确率。

## 特性

- **自然语言查数** — "本月各产品 GMV 排名？" → 自动 SQL → 执行 → 分析 → 图表
- **多轮对话** — 上下文追问，PostgreSQL 持久化会话状态
- **多数据源** — ClickHouse / MySQL / PostgreSQL / SQLite / Oracle / MSSQL（内置 SQLite 演示库，零配置体验）
- **流式 SSE** — 13 种事件实时推送推理链、Token、8 个节点进度
- **安全校验** — sqlglot 只读 AST 白名单、列权限/行过滤、结果脱敏、SSRF 防护和查询审计
- **Skills 系统** — 可扩展技能，关键词/意图/表名三重匹配自动激活
- **知识库** — 上传 PDF/Word/TXT/MD，智能分块 + ChromaDB 向量索引
- **共享缓存** — 本地 JSON 或 Redis 后端，支持连接级 Schema/枚举缓存及 TTL
- **依赖与租户隔离** — `AppContext` 管理应用资源，`TenantPolicy` 集中执行认证和租户边界
- **Web UI** — React + Ant Design，提供强制登录、平台管理、租户/用户治理和业务分析页面

## 快速开始

### 环境要求

- Python 3.14.0（精确版本，不支持降级或升级）
- PostgreSQL 16+（必需，用于账号、租户、配置、会话和审计持久化）
- Redis 7+（可选，用于多实例共享的数据源内容缓存）
- Node.js 18+（前端开发）
- Docker Compose v2（可选，用于启动本地依赖）

### 1. 克隆项目

从本仓库页面的 **Code → HTTPS** 复制克隆地址，替换下方的 `<仓库地址>`。

```bash
git clone "<仓库地址>" DataAnalysisAgent
cd DataAnalysisAgent
```

### 2. 安装 Python 依赖

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

也可以按开发依赖安装，使 pytest 和 coverage 可用：

```bash
pip install -e ".[dev]"
```

核心依赖包括 `fastapi`、`langgraph`、`langchain`、`sqlalchemy`、`chromadb`、`sqlglot`、`redis` 和 `structlog`。

### 3. 配置

系统实际配置维护在 Git 忽略的 `config/app.yaml`，仓库提供 `config/app.example.yaml`。
加载优先级为：构造参数 > 环境变量 > `.env` > YAML > 代码默认值；实际配置不存在时自动读取
example，也可通过 `APP_CONFIG_PATH` 指向其他 YAML。业务数据源只能在应用的数据源管理页面
新增或导入 JSON；密码加密保存到 PostgreSQL。旧数据源 YAML 和环境变量定义不再读取。

密钥建议通过部署环境或本地 `.env` 覆盖，不要提交真实值：

```bash
cp .env.example .env
cp config/app.example.yaml config/app.yaml
```

首次启动至少配置状态库、固定超级管理员密码和 LLM：

```env
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/data_agent
SUPER_ADMIN_USERNAME=admin
SUPER_ADMIN_PASSWORD=replace-with-a-strong-password
JWT_SECRET=replace-with-at-least-32-random-characters
# LLM 模型、服务地址和凭证请在管理后台配置
```

首次启动会运行迁移并创建唯一的 `users.id=1` 超级管理员。后续启动不会使用配置密码覆盖已有账号。
开发模式未配置持久凭证密钥时会生成进程级临时密钥，只适合不保存动态数据源的短期演示。

### 4. 启动后端

```bash
python -m src.main
```

输出 `Application startup complete.` 表示成功。访问：

- 后端：http://localhost:8000
- API 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/api/v1/health

### 5. 启动前端（可选）

```bash
cd frontend
npm install
npm run dev
```

前端运行在 http://localhost:5173 ，Vite 代理将 `/api` 请求转发到后端 8000 端口。

### 6. 首次登录与查询

打开前端后使用 `SUPER_ADMIN_USERNAME` / `SUPER_ADMIN_PASSWORD` 登录。固定超级管理员可进入
“平台管理”创建租户和用户，也可管理系统 Skills、系统知识库和系统 MCP；普通用户看不到这些
`system` 内容。完成账号配置后选择数据源并发送查询。

系统会自动生成 SQL、执行查询、分析结果并展示图表。

## Docker Compose 本地依赖

开发者个人使用的 `docker-compose.yml` 只用于按需启动本地数据库与中间件，已加入
`.gitignore`，不属于仓库部署交付物。现有本地文件可以继续使用；生产部署统一从
`docker-compose.example.yml` 创建实际编排。

## Linux Docker Compose 生产部署

生产栈包含独立前端、后端、PostgreSQL 和 Redis 容器。浏览器只访问前端 Nginx，`/api/`
通过 Compose 内部网络转发到 FastAPI；后端、数据库和 Redis 不发布宿主机端口。

```bash
cp .env.example .env
cp docker-compose.example.yml docker-compose.yml
cp config/app.example.yaml config/app.yaml

# 生成 URL 安全密码和生产密钥，把结果写入 .env
openssl rand -hex 24   # POSTGRES_PASSWORD
openssl rand -hex 24   # REDIS_PASSWORD
openssl rand -hex 32   # JWT_SECRET
openssl rand -hex 32   # CREDENTIAL_ENCRYPTION_KEY
openssl rand -hex 24   # SUPER_ADMIN_PASSWORD
```

`POSTGRES_PASSWORD` 与 `DATABASE_URL`、`REDIS_PASSWORD` 与 `REDIS_URL` 必须保持一致：

```dotenv
POSTGRES_DB=data_agent
POSTGRES_USER=data_agent
POSTGRES_PASSWORD=<postgres-password>
DATABASE_URL=postgresql+asyncpg://data_agent:<postgres-password>@postgres:5432/data_agent

REDIS_PASSWORD=<redis-password>
REDIS_URL=redis://:<redis-password>@redis:6379/0
```

检查配置并启动：

```bash
docker compose config
docker compose build --pull
docker compose up -d
docker compose ps
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/api/v1/health
```

运行数据均挂载在宿主机，升级或重建容器不会删除：

| 路径 | 内容 |
|------|------|
| `config/app.yaml` | 后端应用配置，只读挂载 |
| `data/postgres/` | PostgreSQL 状态数据 |
| `data/redis/` | Redis AOF 数据 |
| `data/backend/` | Chroma、受管 Skills、系统知识与本地缓存 |
| `data/model-cache/` | Chroma ONNX 模型缓存 |
| `logs/backend/` | 后端七天轮转日志 |

```bash
# 查看日志和滚动升级
docker compose logs -f backend frontend
docker compose build --pull
docker compose up -d --remove-orphans

# 停止服务但保留全部 bind mount 数据
docker compose down
```

公网部署必须在宿主机 Nginx/Caddy、负载均衡或 Ingress 配置 HTTPS，再转发到
`127.0.0.1:8080`。完整拓扑、备份和网段约束见 `spec/27-container-deployment.md`。

## 配置项全表

### LLM

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `LLM_TEMPERATURE` | 生成温度 | 0.0 |
| `LLM_MAX_TOKENS` | 最大 Token 数 | 4096 |
| `LLM_TIMEOUT` | 超时（秒） | 60 |
| `LLM_STREAM_CHUNK_TIMEOUT` | 流式首块超时（秒），触发非流式回退 | 30 |
| `CHEAP_LLM_MODEL` | 摘要/低成本任务模型 | deepseek-v4-pro |

### 嵌入模型

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `EMBEDDING_MODEL_PATH` | 本地 `all-MiniLM-L6-v2` 路径 | 留空自动从 HuggingFace 下载（~80MB）|
| `CHROMA_PERSIST_DIR` | ChromaDB 数据目录 | ./chroma_data |
| `CHROMA_COLLECTION_NAME` | ChromaDB collection 名 | data_agent_knowledge |

### 会话持久化

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `DATABASE_URL` | PG 连接串（`postgresql+asyncpg://`）| —（留空用内存） |
| `RUN_MIGRATIONS_ON_STARTUP` | 启动时运行版本化迁移 | true |

Docker 快速启动 PG：

```bash
docker run -d --name postgres -p 5432:5432 \
  -e POSTGRES_PASSWORD=your_password \
  postgres:16-alpine

# 创建数据库
docker exec -it postgres psql -U postgres -c "CREATE DATABASE data_agent;"
```

### Redis 与共享缓存

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `REDIS_URL` | 应用连接 Redis 的 URL，可包含用户名、密码和 DB 编号 | redis://localhost:6379/0 |
| `DATASOURCE_CACHE_BACKEND` | `local` 使用文件缓存，`redis` 使用共享缓存 | local |
| `DATASOURCE_CACHE_DIR` | 本地缓存目录 | ./data/cache/datasource |
| `DATASOURCE_CACHE_TTL_SECONDS` | 数据源内容缓存 TTL（秒） | 604800 |
| `DATASOURCE_CACHE_REDIS_PREFIX` | Redis key 命名空间 | data-agent:datasource-cache |
| `REDIS_PASSWORD` | Compose Redis 密码，不直接被应用读取 | — |

使用 Compose Redis 时，`REDIS_URL` 中的密码必须与 `REDIS_PASSWORD` 一致：

```env
REDIS_PASSWORD=replace-with-a-strong-password
REDIS_URL=redis://:replace-with-a-strong-password@localhost:6379/0
DATASOURCE_CACHE_BACKEND=redis
```

当前 Redis 后端用于数据源内容共享缓存；API 登录、注册和查询限流仍是进程内实现，多 worker 生产部署不能把 Redis 服务存在等同于已启用分布式限流。

### Skills

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `SKILLS_DIR` | 内置 Skills 目录 | skills |
| `EXTRA_SKILLS_DIRS` | 额外目录（分号分隔） | — |

### 认证与多租户

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `MULTI_TENANT` | 是否启用跨租户数据隔离；不影响强制登录 | false |
| `REGISTRATION_ENABLED` | 是否开放登录页公开注册 | false |
| `SUPER_ADMIN_USERNAME` | 固定 `users.id=1` 超级管理员用户名 | admin |
| `SUPER_ADMIN_PASSWORD` | 首次创建超级管理员所需密码 | — |
| `JWT_SECRET` | JWT 签名密钥，生产至少 32 字符 | — |
| `ADMIN_API_KEY` | 平台管理操作密钥，生产至少 32 字符 | — |
| `CORS_ALLOWED_ORIGINS` | 可信前端 origin，多个值用逗号分隔 | 空 |
| `LOGIN_MAX_PER_HOUR` | 单进程每 IP+用户名每小时登录上限 | 20 |
| `LOGIN_LOCKOUT_THRESHOLD` | 账号连续失败锁定阈值 | 5 |
| `LOGIN_LOCKOUT_MINUTES` | 账号锁定分钟数 | 15 |

所有模式都必须登录。`MULTI_TENANT=false` 仅关闭跨租户隔离并使用默认租户，不会开放匿名访问；首次启动必须配置状态数据库和超级管理员密码。

### 数据源密码

| 变量 | 说明 |
|------|------|
| `MYSQL_PASSWORD` | MySQL 密码 |
| `PG_PASSWORD` | PostgreSQL 密码 |
| `ORACLE_PASSWORD` | Oracle 密码 |
| `MSSQL_PASSWORD` | MSSQL 密码 |

### 其他

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `CREDENTIAL_ENCRYPTION_KEY` | 凭证加密主密钥，生产至少 32 字符 | 无；生产必填 |
| `DATASOURCE_HOST_ALLOWLIST` | 允许访问私网的数据库主机、IP 或 CIDR | 空（仅允许公网地址） |
| `CORS_ALLOWED_ORIGINS` | 允许跨域的前端 origin，逗号分隔 | 空（拒绝跨域） |
| `SECURITY_HSTS_SECONDS` | 生产 HTTPS 的 HSTS 时长 | 31536000 |
| `MAX_QUERIES_PER_HOUR` | 每小时最大查询数 | 100 |
| `MAX_SQL_CHARS` | 统一 SQL 执行入口允许的最大字符数 | 20000 |
| `MAX_EXECUTION_TIME` | SQL 执行超时（秒） | 30 |
| `ENV` | 运行环境（dev 开启 /docs）| prod |
| `LOG_LEVEL` | 日志级别 | INFO |

### 可选数据库驱动

```bash
# MySQL 数据源需要
pip install aiomysql>=0.2.0

# PostgreSQL 数据源需要
pip install asyncpg>=0.30.0

# ClickHouse 数据源需要
pip install clickhouse-connect>=0.8.0
```

## API 概览

### 对话
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/chat` | 主端点（`stream=true` 返回 SSE） |

### Skills
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/skills` | 列出所有 Skill |
| POST | `/api/v1/skills/upload` | 上传 SKILL.md |
| POST | `/api/v1/skills/refresh` | 重新扫描 |
| PUT | `/api/v1/skills/{n}/toggle` | 启用/禁用 |
| DELETE | `/api/v1/skills/{n}` | 删除（内置禁止） |

### 知识库
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/knowledge` | 列出条目（?category=&search=） |
| GET | `/api/v1/knowledge/docs` | 列出已索引文档 |
| POST | `/api/v1/knowledge/docs/upload` | 上传文档（?strategy=&chunk_size=） |
| GET | `/api/v1/knowledge/upload/status` | 异步任务进度 |
| GET | `/api/v1/knowledge/docs/{n}/content` | 文档内容（PDF/Word/TXT） |
| GET | `/api/v1/knowledge/docs/{n}/raw` | 原始文件（PDF iframe） |
| DELETE | `/api/v1/knowledge/{id}` | 删除条目 |
| DELETE | `/api/v1/knowledge/docs/{n}` | 删除文档 |

### 表结构 / 数据源 / 历史 / 健康
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/schema/tables` | 表列表（?datasource=&search=） |
| GET | `/api/v1/schema/tables/{n}` | 表详情 |
| POST | `/api/v1/schema/refresh` | 刷新 Schema |
| GET/POST/DELETE | `/api/v1/datasources` | 数据源 CRUD |
| GET | `/api/v1/history` | 查询历史（?datasource=&search=） |
| GET | `/api/v1/health` | 健康检查 |

## 项目结构

```
DataAnalysisAgent/
├── src/
│   ├── api/            # FastAPI 路由、中间件、SSE 和后台任务
│   ├── app_context.py  # 应用级依赖容器与资源生命周期
│   ├── config.py       # pydantic-settings 配置管理
│   ├── connectors/     # 6 种数据库连接器
│   ├── datasource/     # 数据源注册/发现/Schema 提取/凭证加密
│   ├── graph/          # LangGraph 工作流、状态与条件路由
│   │   └── nodes/      # 意图、Schema、SQL、执行、分析和响应节点
│   ├── knowledge/      # ChromaDB/Redis 缓存、文档解析和知识治理
│   ├── llm/            # LLM 工厂 + 模型适配器
│   │   └── adapters/   # DeepSeek / OpenAI / Anthropic 适配器
│   ├── mcp_client/     # MCP 客户端管理 + Server 暴露
│   ├── memory/         # PostgresSaver/MemorySaver + 上下文裁剪 + 历史存储
│   ├── security/       # 租户策略、网络策略、权限校验和数据脱敏
│   ├── tools/          # 统计分析引擎（趋势/异常/集中度/相关）
│   └── skill_manager.py
├── frontend/           # React 18 + TypeScript 5 + Ant Design 5 + ECharts
├── skills/             # 内置 Skills（data-quality-check / custom-report 等）
├── spec/               # 模块化技术规格与整改设计
├── features/           # 模块化功能清单和完成状态
├── tests/              # 测试
├── docs/metrics/       # 业务指标文档（GMV 等）
├── config/             # app/datasources example；实际配置由部署方复制且忽略
├── docker-compose.example.yml # Linux 生产 Compose 模板
├── docker-compose.yml  # 本地实际 Compose，Git 忽略
├── Dockerfile          # 后端 Python 多阶段镜像
├── .dockerignore       # 后端构建上下文过滤
└── scripts/            # 辅助脚本
```

## 架构

```
POST /api/v1/chat
  │
  ├─ AuthMiddleware       JWT/API Key、租户身份和请求上下文
  ├─ TenantPolicy         认证门禁、数据源/知识范围和写权限
  ├─ prepare_turn         恢复会话状态并准备本轮输入
  ├─ classify_intent      意图识别、Skills 激活和路径选择
  ├─ retrieve_schema      授权 Schema、知识库和枚举值检索
  ├─ decompose_query      复杂问题拆解与依赖规划
  ├─ generate_sql         LLM 生成方言 SQL（含重试上下文）
  ├─ layer3_validate      只读 AST、列权限和行过滤校验
  ├─ layer4_explain       EXPLAIN 预执行与成本检查
  ├─ execute_sql          有界读取、超时、脱敏和审计
  ├─ analyze_result       统计分析与 LLM 洞察
  ├─ generate_chart       ECharts 图表配置
  └─ build_response       响应组装、历史和检查点持久化
```

每个 FastAPI 应用拥有独立 `AppContext`。Registry、缓存、向量存储、PostgreSQL pool、MCP 和 Skill 等资源按需初始化，并在应用关闭时按创建逆序释放。兼容的 `get_*()` 工厂会委托给当前 Context，测试可以直接注入隔离资源。

多租户逻辑集中在 `TenantPolicy`：`tenant_id=0` 表示系统范围，`tenant_id=1` 表示默认租户。业务模块不直接判断 `MULTI_TENANT`，而是通过统一策略获得身份、过滤数据源并限制知识写入范围。

## 开发与测试

日常测试不会调用远程 LLM：

```bash
# 单元测试和可用的本地模型测试
python -m pytest -m "not live_llm"

# 仅本地模型集成测试；服务未启动时默认跳过
python -m pytest -m local_llm

# 显式允许远程模型测试
RUN_LIVE_LLM_TESTS=1 python -m pytest -m live_llm
```

完整质量检查：

```bash
python -m coverage run --branch -m pytest -q -m "not live_llm"
python -m coverage report --fail-under=67
python -m compileall -q src tests

cd frontend
npm run build
```

coverage 配置位于 `pyproject.toml`，当前门禁要求 branch coverage 不低于 67%。

## 生产部署检查

生产环境至少完成以下配置后再启动：

1. 设置 `ENV=prod`，配置不少于 32 字符的 `JWT_SECRET`；按部署需求选择 `MULTI_TENANT=true/false`。
2. 生成独立的 `CREDENTIAL_ENCRYPTION_KEY`，首次启动通过安全环境注入 `SUPER_ADMIN_PASSWORD`。
3. 配置状态库 `DATABASE_URL`；每个业务数据源必须使用独立只读账号，不得拥有 DDL/DML 权限。
4. 将 `CORS_ALLOWED_ORIGINS` 限制为实际前端域名；HTTPS 部署保留 HSTS 和其他安全响应头。
5. 私网数据源必须显式加入 `DATASOURCE_HOST_ALLOWLIST`，避免开放任意内网目标。
6. Redis 不应直接暴露公网；生产使用强密码、网络 ACL，并根据备份要求管理 AOF/快照。
7. 将日志目录挂载到持久存储。应用日志每日轮转并保留 7 天，审计合规需要更长留存时应由日志平台归档。
8. Compose 仅发布前端端口；使用 HTTPS 入口反向代理 `127.0.0.1:8080`，禁止直接发布后端、PostgreSQL 和 Redis。

生产启动会执行配置门禁；认证、凭证密钥或状态数据库配置不完整时会直接失败，不会降级到匿名模式。

## 常见问题

**启动时 ChromaDB 模型下载慢？**

设置 `EMBEDDING_MODEL_PATH` 指向本地已下载的 `all-MiniLM-L6-v2` 目录。

**PostgresSaver 不可用，降级到 MemorySaver？**

检查 `DATABASE_URL` 是否正确，PG 是否运行，数据库 `data_agent` 是否存在。程序会自动创建，需确保 PG 用户有 CREATE DATABASE 权限。

**Redis 健康检查失败或应用报 `Authentication required`？**

先运行 `docker compose ps redis` 和 `docker compose logs redis`。确认 `.env` 中 `REDIS_PASSWORD` 与 `REDIS_URL` 密码一致；修改密码后需要重建容器：`docker compose up -d --force-recreate redis`。

**配置了 Redis 但缓存仍写入本地目录？**

设置 `DATASOURCE_CACHE_BACKEND=redis` 后重启应用。仅配置 `REDIS_URL` 不会自动切换后端，这是为了让单机开发保留可预测的本地回退。

**数据源执行失败 / 返回空？**

默认使用 `demo` 数据源（内存 SQLite，含 15 条订单）。如果切换到 `mysql_test` 等外部数据源，需确认本地能连接到对应数据库。

**前端页面空白？**

确保后端先启动（8000 端口），且 Vite 代理配置正确（`vite.config.ts` 中 `/api` → `http://localhost:8000`）。

**知识库上传 PDF/Word 显示不全？**

纯文本型 PDF 可正常提取。扫描件（图片型 PDF）的文本提取受限，但在详情弹窗中可通过 iframe 查看原始 PDF。

## 设计与进度文档

- `spec/README.md`：技术规格索引
- `features/README.md`：功能状态索引
- `CODE_GUIDE.md`：代码结构、数据流和扩展入口

## License

上游项目 [linFeng185/DataAnalysisAgent](https://github.com/linFeng185/DataAnalysisAgent#license) 声明采用 [MIT 许可证](https://opensource.org/license/mit)。原项目的版权归原作者及相关权利人所有。
