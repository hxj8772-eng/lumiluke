# Lumi RAG MCP 服务

Docker Compose 启动独立的 `lumi-rag-mcp` 服务，向 MCP 客户端暴露 `search_knowledge_base`。默认只将端口映射到本机 `http://127.0.0.1:18765/mcp`，适合本地演示，不提供生产环境认证。

调用链：Agent → MCP 客户端 → MCP 服务 → Lumi 的 `/search` → 原有工具管理器和知识库。其他业务工具仍在 Lumi 内部执行。现有 `/search` 接口保留。

Lumi 使用自实现的精简无状态 Streamable HTTP 客户端进行工具发现和调用；Agent 给模型的工具 Schema 仍来自本地配置。检索缓存、超时和熔断仍由后端工具管理器处理，MCP 通信本身另有超时处理。

在项目根目录启动：

```powershell
docker compose up -d --build
```

另一个 MCP 客户端可连接本机地址，也可使用本目录的 `client_demo.py` 和 `requirements.txt` 查看工具 Schema 并执行检索。容器内的 Lumi 使用 `LUMI_RAG_MCP_URL` 访问 MCP 服务；该配置为空时使用原有本地调用方式。
