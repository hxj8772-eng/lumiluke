import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mcp.tool_manager import MCPToolManager, ToolResult


class AdaptiveToolPathTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_retriever_uses_governed_call_without_second_rerank(self):
        manager = MCPToolManager.__new__(MCPToolManager)
        owner = SimpleNamespace(handles_full_retrieval=True)
        handler = SimpleNamespace(__self__=owner)
        manager._tools = {'knowledge_search': SimpleNamespace(handler=handler)}
        manager.call = AsyncMock(return_value=ToolResult(True, [{'title': 'policy'}], 'knowledge_search'))
        manager.rewrite_query = AsyncMock(side_effect=AssertionError('duplicate rewrite'))
        manager._rerank = AsyncMock(side_effect=AssertionError('duplicate rerank'))
        result = await manager.search_with_rewrite('knowledge_search', '退款', top_k=3)
        manager.call.assert_awaited_once()
        self.assertTrue(result.reranked)

    async def test_fallback_is_not_claimed_as_reranked(self):
        manager = MCPToolManager.__new__(MCPToolManager)
        handler = SimpleNamespace(__self__=SimpleNamespace(handles_full_retrieval=True))
        manager._tools = {'knowledge_search': SimpleNamespace(handler=handler)}
        manager.call = AsyncMock(return_value=ToolResult(True, [{'fallback': True}], 'knowledge_search', error='failed'))
        result = await manager.search_with_rewrite('knowledge_search', '退款')
        self.assertFalse(result.reranked)

    def test_cache_invalidation_is_scoped(self):
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._cache = {'knowledge_search:abc': 1, 'other:def': 2}
        manager.invalidate_cache('knowledge_search')
        self.assertEqual(manager._cache, {'other:def': 2})
