import asyncio
import unittest
from collections import deque
from types import SimpleNamespace

from agents.agent_orchestrator import AgentOrchestrator, AgentType, OrchestratorResult, Request, TechnicalAgent, build_shared_rag_tools


class SequenceClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = self

    async def create(self, **kwargs):
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class FakeManager:
    async def search_with_rewrite(self, name, query, top_k):
        return SimpleNamespace(success=True, reranked=True, data=[{
            'title': 'shipping', 'source': 'shipping.md', 'chunk': 1, 'score': 0.7,
        }])


class ToolTraceTests(unittest.TestCase):
    def _call_agent(self, following):
        call = SimpleNamespace(content=[{'type': 'tool_use', 'id': '1',
            'name': 'search_knowledge_base', 'input': {'query': '物流'}}], stop_reason='tool_use')
        agent = TechnicalAgent(SequenceClient([call] + following), 'test')
        agent.set_shared_tools(build_shared_rag_tools(FakeManager()))
        return asyncio.run(agent.handle(Request(message='物流', user_id='u', conv_id='c')))

    def test_success_records_retrieval_source(self):
        response = self._call_agent([SimpleNamespace(content=[{'type': 'text', 'text': '完成'}], stop_reason='end_turn')])
        self.assertTrue(response.success)
        self.assertEqual(response.tool_traces[0]['sources'][0]['source'], 'shipping.md')
        self.assertEqual(response.tool_traces[0]['sources'][0]['chunk'], 2)

    def test_traces_survive_subsequent_model_failure(self):
        response = self._call_agent([RuntimeError('temporary')])
        self.assertFalse(response.success)
        self.assertEqual(response.tool_traces[0]['tool_name'], 'search_knowledge_base')

    def test_recorded_trace_uses_plain_escalated_key(self):
        orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
        orchestrator._recent_tool_traces = deque(maxlen=10)
        orchestrator._record_tool_trace(OrchestratorResult('req', 'done', AgentType.GENERAL, None, escalated=True))
        trace = orchestrator.get_tool_trace('req')
        self.assertTrue(trace['escalated'])
        self.assertEqual(set(trace), {'request_id', 'timestamp', 'intent', 'primary_agent', 'supporting_agents',
                                      'tools_used', 'tool_calls', 'escalated', 'latency_ms'})
