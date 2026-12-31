"""Regressions for user-scoped Chroma episodic memory filters."""

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch


def _load_manager():
    # Production has these dependencies. Local unit tests can use stubs because
    # __init__ is bypassed and no network service or model is needed.
    stubs = {}
    if importlib.util.find_spec('chromadb') is None:
        stubs['chromadb'] = types.ModuleType('chromadb')
    if importlib.util.find_spec('redis') is None:
        redis_module = types.ModuleType('redis')
        redis_module.__path__ = []
        redis_async = types.ModuleType('redis.asyncio')
        redis_module.asyncio = redis_async
        stubs.update({'redis': redis_module, 'redis.asyncio': redis_async})
    if importlib.util.find_spec('anthropic') is None:
        anthropic = types.ModuleType('anthropic')
        anthropic.AsyncAnthropic = type('AsyncAnthropic', (), {})
        stubs['anthropic'] = anthropic
    with patch.dict(sys.modules, stubs):
        from memory.conversation_memory import MemoryManager
        return MemoryManager


MemoryManager = _load_manager()


class FakeChromaCollection:
    def __init__(self, rows):
        self.rows = rows
        self.filters = []

    def query(self, *, query_texts, n_results, where):
        self.filters.append(where)
        # Mimic Chroma's top-level filter validation, catching the old bug.
        if len(where) != 1:
            raise ValueError('Expected where to have exactly one operator')
        criteria = where['$and'] if '$and' in where else [where]
        rows = [r for r in self.rows if all(
            all(r.get(key) == value for key, value in criterion.items())
            for criterion in criteria
        )]
        return {'documents': [[row['text'] for row in rows[:n_results]]]}


class EpisodicRetrievalTests(unittest.IsolatedAsyncioTestCase):
    def make_manager(self, rows):
        manager = MemoryManager.__new__(MemoryManager)
        manager._episodic = FakeChromaCollection(rows)
        return manager

    async def test_same_session_first_and_user_scoped_fallback(self):
        manager = self.make_manager([
            {'user_id': 'alice', 'conv_id': 'old', 'text': 'older conversation'},
            {'user_id': 'bob', 'conv_id': 'current', 'text': 'another user private'},
            {'user_id': 'alice', 'conv_id': 'current', 'text': 'current conversation'},
        ])
        result = await manager._search_episodic('alice', 'current', '订单')
        self.assertEqual(result, ['current conversation', 'older conversation'])
        self.assertEqual(manager._episodic.filters, [
            {'$and': [{'user_id': 'alice'}, {'conv_id': 'current'}]},
            {'user_id': 'alice'},
        ])
        self.assertNotIn('another user private', result)

    async def test_full_same_session_does_not_trigger_fallback(self):
        manager = self.make_manager([
            {'user_id': 'alice', 'conv_id': 'current', 'text': f'memory {i}'}
            for i in range(5)
        ])
        result = await manager._search_episodic('alice', 'current', '订单')
        self.assertEqual(len(result), 5)
        self.assertEqual(len(manager._episodic.filters), 1)

    async def test_empty_query_does_not_search(self):
        manager = self.make_manager([])
        self.assertEqual(await manager._search_episodic('alice', 'current', '  '), [])
        self.assertEqual(manager._episodic.filters, [])


if __name__ == '__main__':
    unittest.main()
