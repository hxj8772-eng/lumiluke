# Lumi · 智能客服 Agent

Lumi 是一个面向电商客服的多 Agent 系统。用户问“登录一直报 401，银行卡又被扣了两次”，系统可以并行排查登录故障和核对账单字段，再合并成一条回复。用户追问“退款多久能到账”时，Agent 可以结合会话记录，通过 MCP 查询政策，并给出可核对的文档来源。

[查看 MCP 接入说明](mcp_demo/README.md) · [查看政策检索评测集](evaluation/policy_benchmark/README.md)

## 快速开始

### 1. 准备环境

- Docker
- Docker Compose
- `ANTHROPIC_API_KEY`

如果使用兼容 Anthropic 协议的第三方模型服务，也可以配置：

```env
ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
ANTHROPIC_MODEL=deepseek-v4-pro
ANTHROPIC_API_KEY=your_key
```

### 2. 配置环境变量

复制示例配置：

```bash
cp .env.example .env
```

最少确认这些变量可用：

```env
ANTHROPIC_API_KEY=your_api_key
REDIS_PASSWORD=echomind123
```

### 3. 启动服务

推荐直接启动全栈：

```bash
docker compose up -d --build
```

查看状态：

```bash
docker compose ps
```

看日志：

```bash
docker compose logs -f echomind
```

### 4. 访问入口

- API: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`
- Nginx: `http://localhost`
- Health: `http://localhost:8000/health`

## 核心功能

### 意图识别与多 Agent 协作

[意图识别器](core/intent_recognizer.py) 定义了 19 类意图。它结合 LLM 示例分类、模板向量相似度和关键词规则，输出细粒度意图、意图组、置信度、紧急度和实体。例如，退款 `refund` 和重复扣款 `payment_issue` 都归入 `billing`，但需要核对的信息不同。

[编排器](agents/agent_orchestrator.py) 根据识别结果和问题内容选择主 Agent。低置信度的 `other` 或部分模糊描述会触发澄清。跨领域问题由主 Agent 和辅助 Agent 并行处理，再由 `ResponseComposer` 汇总。

| Agent | 处理场景 | 典型行为 |
| --- | --- | --- |
| General | 通用咨询、信息不足 | 检查已有信息，提示用户补充必要字段 |
| Technical | 登录故障、应用崩溃 | 查询错误码，给出排障步骤 |
| Billing | 退款、发票、扣款异常 | 核验账单字段、比较金额、查阅退款政策 |
| Escalation | 转人工、紧急升级 | 标记 `escalated=true`，整理已识别的信息 |

升级标记供后续人工接手。当前演示使用本地工具核验用户提供的信息，实际订单状态和退款进度需要业务系统提供。

### Skills 与工具调用

[Skill 加载器](core/skill_loader.py) 根据 Agent 类型和消息关键词选择 Markdown 规则，注入系统提示词。修改 [Skills](skills/) 后，调用 `POST /skills/reload` 重新加载，使用 `GET /skills` 检查加载结果。

[工具定义](agents/tools.py) 为各 Agent 提供工具白名单和 JSON Schema。模型返回 `tool_use` 后，Agent 校验工具名称和参数，执行工具，再把 `tool_result` 交给模型。每次 Agent 处理请求最多进行 3 轮工具决策，一轮可以包含多个工具调用。

业务工具在进程内执行。知识库工具 `search_knowledge_base` 通过 [MCP 客户端](agents/rag_mcp_client.py) 发现并调用独立的 [MCP 服务](mcp_demo/server.py)。服务将查询转发给 Lumi 的 `POST /search`。未配置 `LUMI_RAG_MCP_URL` 时，Agent 直接调用本地工具管理器。

### 电商政策检索

[政策知识库](knowledge/adaptive_policy/) 包含 39 篇演示文档，覆盖物流、退款、优惠和售后等场景。政策文档和评测集来自 [Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag)，[许可证](knowledge/ADAPTIVE_RAG_LICENSE.txt) 随项目保留。

[检索实现](mcp/adaptive_knowledge_base.py) 按以下步骤处理文档和查询。

1. **建索引**。先按 Markdown 标题划分章节，再用 500 字符窗口切片，相邻窗口重叠 60 字符。片段正文、元数据和 BGE 向量写入 ChromaDB，BM25 索引在服务进程内构建。
2. **双路召回**。jieba 分词配合 BM25 匹配关键词，`BAAI/bge-small-zh-v1.5` 配合余弦距离检索语义相近的片段。
3. **融合与重排**。RRF 按两路排名融合候选片段，`BAAI/bge-reranker-base` 对问题与片段逐对打分，返回前 K 个片段，默认 K 为 5。
4. **核对依据**。`/chat` 从工具轨迹提取 `knowledge_sources`，按文档和片段去重。字段 `chunk` 从 1 开始编号，`score` 是重排分数。

[工具管理器](mcp/tool_manager.py) 对检索结果缓存 300 秒，单次执行超时为 30 秒。连续失败 5 次触发熔断，60 秒后允许探测。知识库不可用时返回降级提示，MCP 服务会将其作为工具错误处理。

### 会话记忆

| 存储 | 内容与用途 |
| --- | --- |
| Redis 工作记忆 | 按 `user_id + conv_id` 保存消息列表和累计摘要，两者分开存储，过期时间为 24 小时 |
| ChromaDB 情景记忆 | 每次压缩保存一份本批摘要，优先检索当前会话，再从同一用户的历史会话补充相关记录 |
| ChromaDB 用户画像 | 按用户保存偏好和关键实体，回复生成后异步更新 |

[记忆模块](memory/conversation_memory.py) 按消息条数触发压缩。一问一答算 2 条，达到 15 条时，LLM 摘要较早的消息，保留最近 5 条原文。累计摘要最多 800 字符。下一轮请求复用返回的 `conv_id`，Agent 就能结合会话摘要、近期消息、相关历史和用户画像处理追问。

### 监控与评测

- **单次请求**。用 `request_id` 查询工具轨迹，查看调用参数、执行状态、耗时、缓存命中、重排标记和检索来源。默认在进程内保留最近 200 条请求记录。
- **运行监控**。`GET /monitor` 汇总 Agent 和工具的运行数据、告警及路由建议。Prometheus 按配置抓取 `/metrics`。
- **意图与对话评测**。`POST /eval/run` 默认使用 11 条意图样例和 5 组对话样例，支持自定义用例。意图评测计算 Accuracy 和 Macro-F1。对话评测直接调用编排器生成回答，由 LLM-as-Judge 从相关性、准确性、完整性和帮助性四个维度评分，并与上次结果比较。
- **检索评测**。[离线脚本](evaluation/policy_retrieval_eval.py) 直接测试检索器。65 道政策问题带有文档级相关性标注，默认取前 5 个片段，按文档去重后计算 Precision@1、Recall@3、Hit@1、Hit@3 和 MRR。这里的耗时仅覆盖检索环节。

## 运行时架构

```mermaid
flowchart TD
    U[客户端] --> N[Nginx]
    N --> A["FastAPI POST /chat"]
    A --> M[读取会话记忆]
    M --> I[意图识别]
    I --> O[Agent 编排器]
    O -->|需要澄清| R[生成追问]
    O -->|单领域或多领域| G[单 Agent 或多 Agent 并行]
    G --> L[注入 Skills 和工具定义后调用 LLM]
    L -->|业务工具| T[本地 handler]
    T -->|工具结果| L
    L -->|知识检索| C[MCP Client]
    C --> S[MCP Server]
    S --> Q["FastAPI POST /search"]
    Q --> K[工具管理器与混合检索]
    K -->|检索片段| S
    S -->|工具结果| C
    C --> L
    L -->|完成回答| R2[返回单个回答或合并多 Agent 回复]
    R --> W[写回本轮消息]
    R2 --> W
    W --> B[返回回复和请求 ID]
    W --> P[后台更新用户画像]
```

客户端也可以直接访问 FastAPI。知识库在启动后后台初始化，使用 `GET /knowledge/stats` 查看就绪状态。评测由独立请求或脚本触发。

## 项目结构

| 路径 | 作用 |
| --- | --- |
| [api/main.py](api/main.py) | FastAPI 入口、服务初始化、对话与管理接口 |
| [agents/agent_orchestrator.py](agents/agent_orchestrator.py) | 路由、并行协作、工具循环和请求轨迹 |
| [agents/tools.py](agents/tools.py) · [agents/rag_mcp_client.py](agents/rag_mcp_client.py) | 工具白名单、本地业务函数与 MCP 客户端 |
| [core/](core/) · [skills/](skills/) | 意图识别、模型输出处理、Skill 加载和业务规则 |
| [memory/conversation_memory.py](memory/conversation_memory.py) | 会话读写、摘要压缩、历史检索和用户画像 |
| [mcp_demo/](mcp_demo/) | 独立 MCP 服务、客户端示例和容器配置 |
| [mcp/](mcp/) · [knowledge/](knowledge/) | 工具治理、混合检索实现和政策语料 |
| [monitor/](monitor/) · [config/](config/) | 运行监控与 Nginx、Prometheus 配置 |
| [evaluation/](evaluation/) · [tests/](tests/) | 意图、对话和检索评测，以及回归测试 |
| [docker-compose.yml](docker-compose.yml) | 服务编排、端口映射和持久化配置 |

## 主要端口

| 服务 | 本机入口 |
| --- | --- |
| Nginx | `http://localhost` |
| Lumi API | `http://localhost:8000` |
| RAG MCP Server | `http://127.0.0.1:18765/mcp` |
| ChromaDB | `localhost:8001` |
| Redis | `localhost:6379` |
| Prometheus | `http://localhost:9090` |

## 开发和调试

打开 [Swagger](http://localhost:8000/docs)，在 `POST /chat` 中提交以下 JSON。

```json
{
  "user_id": "demo-user",
  "message": "请查一下知识库，银行卡退款审核通过后多久能到账？"
}
```

在响应中检查 `primary_agent`、`tools_used` 和 `knowledge_sources`。继续追问时，沿用相同的 `user_id`，并把首次响应的 `conv_id` 加到下一次请求中。排查某一轮工具调用时，使用该轮的 `request_id`。

| 操作 | 接口 |
| --- | --- |
| 查询单次工具轨迹 | `GET /trace/tool/{request_id}` |
| 查看最近 20 条轨迹 | `GET /trace/tools?limit=20` |
| 直接检索政策 | `POST /search`，通过查询参数传入 `query` 和 `top_k` |
| 批量导入或上传文档 | `POST /knowledge/add` 或 `POST /knowledge/upload` |
| 查看索引状态和片段数 | `GET /knowledge/stats` |
| 运行意图与对话评测 | `POST /eval/run` |

在项目根目录运行以下命令，可用正在运行的后端容器执行政策检索评测。每次运行请使用新的报告文件名。

```bash
docker compose exec echomind python -m evaluation.policy_retrieval_eval --adaptive --chroma-host chromadb --chroma-port 8000 --output /app/data/eval/policy_report.json
```

报告保存到本机 `data/eval/policy_report.json`。更多参数见[评测说明](evaluation/policy_benchmark/README.md)。
