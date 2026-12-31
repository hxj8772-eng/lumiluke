import asyncio
from types import SimpleNamespace

from agents.agent_orchestrator import Request, TechnicalAgent


class SequenceClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.messages = self

    async def create(self, **kwargs):
        # Capture the message sequence at call time, before the agent mutates it.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return next(self.responses)


def text_response(text, stop_reason):
    return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason=stop_reason)


def request():
    return Request(message="登录失败", user_id="u1", conv_id="c1")


def test_truncated_text_is_continued_from_existing_response():
    client = SequenceClient([
        text_response("先检查", "max_tokens"),
        text_response("登录信息。", "end_turn"),
    ])
    result = asyncio.run(TechnicalAgent(client, "test-model").handle(request()))

    assert result.success
    assert result.content == "先检查登录信息。"
    assert len(client.calls) == 2
    assert client.calls[1]["messages"][-2]["content"] == [{"type": "text", "text": "先检查"}]
    assert client.calls[1]["messages"][-1]["role"] == "user"


def test_repeated_truncation_is_bounded_and_explicit():
    client = SequenceClient([text_response("片段", "max_tokens") for _ in range(3)])
    result = asyncio.run(TechnicalAgent(client, "test-model").handle(request()))

    assert result.success
    assert len(client.calls) == 3
    assert result.content.startswith("片段片段片段")
    assert "回复因长度限制未完" in result.content


def test_truncated_tool_call_is_not_executed():
    tool_call = {"type": "tool_use", "id": "1", "name": "lookup_error_code", "input": {"error_code": "401"}}
    client = SequenceClient([SimpleNamespace(content=[tool_call], stop_reason="max_tokens")])
    result = asyncio.run(TechnicalAgent(client, "test-model").handle(request()))

    assert not result.success
    assert result.tools_used == []
    assert len(client.calls) == 1


def test_continuations_do_not_use_up_tool_round_budget():
    def tool_call(identifier):
        return SimpleNamespace(
            content=[{"type": "tool_use", "id": identifier, "name": "lookup_error_code", "input": {"error_code": "401"}}],
            stop_reason="tool_use",
        )

    client = SequenceClient([
        tool_call("1"),
        text_response("先", "max_tokens"),
        tool_call("2"),
        text_response("检查", "max_tokens"),
        text_response("身份信息。", "end_turn"),
    ])
    result = asyncio.run(TechnicalAgent(client, "test-model").handle(request()))

    assert result.success
    assert result.tools_used == ["lookup_error_code", "lookup_error_code"]
    assert result.content == "先检查身份信息。"
    assert len(client.calls) == 5
