"""Minimal MCP Streamable HTTP client for Lumi's stateless RAG server."""

import itertools
import json
from typing import Any

import httpx


class RagMCPClient:
    def __init__(self, url: str, timeout: float = 45.0):
        self.url = url
        self.timeout = timeout
        self._ids = itertools.count(1)

    async def search(self, query: str, top_k: int) -> dict[str, Any]:
        headers = {"Accept": "application/json, text/event-stream"}
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
            async def request(method: str, params: dict[str, Any]) -> dict[str, Any]:
                payload = {"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": params}
                response = await client.post(self.url, json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
                if "error" in body:
                    raise RuntimeError(body["error"].get("message", "MCP 请求失败"))
                return body["result"]

            initialized = await request("initialize", {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "lumi-rag-client", "version": "1.0"},
            })
            headers["MCP-Protocol-Version"] = initialized["protocolVersion"]
            response = await client.post(self.url, headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
            response.raise_for_status()
            available = await request("tools/list", {})
            if not any(tool.get("name") == "search_knowledge_base" for tool in available.get("tools", [])):
                raise RuntimeError("MCP Server 未提供知识库检索工具")
            result = await request("tools/call", {
                "name": "search_knowledge_base", "arguments": {"query": query, "top_k": top_k},
            })
            if result.get("isError"):
                raise RuntimeError("MCP 知识库工具调用失败")
            data = result.get("structuredContent")
            if data is None:
                texts = [item.get("text") for item in result.get("content", [])
                         if item.get("type") == "text" and isinstance(item.get("text"), str)]
                if len(texts) == 1:
                    try:
                        data = json.loads(texts[0])
                    except json.JSONDecodeError:
                        pass
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                raise RuntimeError("MCP 知识库返回格式无效")
            return data
