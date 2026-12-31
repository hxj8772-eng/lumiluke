"""Regression tests for the RAG MCP client without external services."""

import unittest
from unittest.mock import patch

import httpx

from agents.rag_mcp_client import RagMCPClient
from agents.tools import build_shared_rag_tools


class RagMCPClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_and_call(self):
        methods = []

        def handler(request):
            import json
            message = json.loads(request.content)
            method = message["method"]
            methods.append(method)
            if method == "notifications/initialized":
                return httpx.Response(202)
            payload = {
                "initialize": {"protocolVersion": "2025-03-26"},
                "tools/list": {"tools": [{"name": "search_knowledge_base"}]},
                "tools/call": {"content": [{"type": "text", "text": '{"results": [{"source": "faq.md"}], "reranked": true}'}]},
            }[method]
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": payload})

        factory = httpx.AsyncClient
        with patch("agents.rag_mcp_client.httpx.AsyncClient", side_effect=lambda **kwargs: factory(transport=httpx.MockTransport(handler), **kwargs)):
            result = await RagMCPClient("http://localhost/mcp").search("退款", 3)
        self.assertEqual(result["results"][0]["source"], "faq.md")
        self.assertEqual(methods, ["initialize", "notifications/initialized", "tools/list", "tools/call"])

    async def test_mcp_failure_reaches_agent_as_failure(self):
        class FailedClient:
            async def search(self, query, top_k):
                raise RuntimeError("unavailable")

        tools = build_shared_rag_tools(None, FailedClient())
        result = await tools["search_knowledge_base"].handler(None, {"query": "退款"})
        self.assertFalse(result["success"])
        self.assertEqual(result["results"], [])


if __name__ == "__main__":
    unittest.main()
