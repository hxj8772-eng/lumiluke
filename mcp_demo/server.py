"""Local MCP demonstration exposing Lumi's existing /search endpoint."""

from contextlib import asynccontextmanager
import os

import httpx
from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from typing import Annotated

mcp = FastMCP(
    "Lumi RAG", stateless_http=True, json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["lumi-rag-mcp:8765", "127.0.0.1:18765", "localhost:18765"],
    ),
)


@mcp.tool()
async def search_knowledge_base(
    query: Annotated[str, Field(min_length=1, description="用户的问题或检索关键词")],
    top_k: Annotated[int, Field(ge=1, le=20, description="返回的片段数量")] = 5,
) -> dict:
    """搜索 Lumi 知识库，返回相关片段和来源。"""
    base_url = os.getenv("LUMI_API_BASE", "http://127.0.0.1:8000").rstrip("/")
    async with httpx.AsyncClient(timeout=45.0, trust_env=False) as client:
        response = await client.post(f"{base_url}/search", params={"query": query, "top_k": top_k})
        response.raise_for_status()
        result = response.json()
    if any(item.get("fallback") for item in result.get("results", []) if isinstance(item, dict)):
        raise RuntimeError("知识库暂时不可用，当前没有可引用的检索证据")
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="Lumi MCP Demo", lifespan=lifespan)
app.mount("/", mcp.streamable_http_app())
