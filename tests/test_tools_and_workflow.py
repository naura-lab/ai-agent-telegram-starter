"""Offline tests for ToolRegistry, AgentWorkflow loop bounds, and HTTP adapter."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Sequence

import httpx

from telegram_agent_starter.agent import (
    AgentMessage,
    AgentResponse,
    AgentWorkflow,
    ConversationStore,
    LocalRuleProvider,
    OpenAICompatibleProvider,
    ToolCall,
    ToolRegistry,
    ToolSpec,
    build_default_tools,
)


class ScriptedProvider:
    """Deterministic fake provider replaying a fixed sequence of AgentResponses."""

    def __init__(self, responses: Sequence[AgentResponse]) -> None:
        self._responses = list(responses)
        self.seen_messages: list[list[AgentMessage]] = []

    async def complete(
        self,
        messages: Sequence[AgentMessage],
        tools_schema: Sequence[dict[str, Any]],
    ) -> AgentResponse:
        del tools_schema
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


def test_default_tools_execute_and_contain_errors() -> None:
    registry = build_default_tools()

    async def boom_tool(value: str) -> str:
        raise RuntimeError(f"unexpected failure on {value}")

    registry.register(
        ToolSpec(
            name="boom",
            description="Failing test tool.",
            parameters_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
            handler=boom_tool,
        )
    )

    stats_raw = asyncio.run(registry.execute("text_stats", {"text": "alpha beta\ngamma"}))
    assert json.loads(stats_raw) == {"characters": 16, "lines": 2, "words": 3}

    missing_raw = asyncio.run(registry.execute("text_stats", {}))
    assert json.loads(missing_raw)["error"] == "missing_required_arguments"

    unknown_raw = asyncio.run(registry.execute("nonexistent", {}))
    assert json.loads(unknown_raw)["error"] == "unknown_tool:nonexistent"

    contained_raw = asyncio.run(registry.execute("boom", {"value": "x"}))
    contained = json.loads(contained_raw)
    assert contained == {"detail": "RuntimeError", "error": "tool_execution_failed"}


def test_workflow_executes_tool_call_and_persists_chat_memory() -> None:
    provider = ScriptedProvider(
        [
            AgentResponse(
                tool_calls=(
                    ToolCall(
                        call_id="call-1",
                        name="text_stats",
                        arguments={"text": "one two three"},
                    ),
                )
            ),
            AgentResponse(content="Counted 3 words accurately."),
            AgentResponse(content="Follow-up acknowledged."),
        ]
    )
    store = ConversationStore(max_messages=6)
    workflow = AgentWorkflow(
        provider=provider,
        tools=build_default_tools(),
        store=store,
        max_tool_steps=3,
    )

    first = asyncio.run(workflow.run_turn(chat_id=42, user_text="Count words"))
    assert first.reply == "Counted 3 words accurately."
    assert first.tool_invocations == ("text_stats",)
    assert first.exhausted_steps is False

    second = asyncio.run(workflow.run_turn(chat_id=42, user_text="Thanks"))
    assert second.reply == "Follow-up acknowledged."
    # Prior user + assistant turn must be present in context of second turn
    roles_in_second_call = [m.role for m in provider.seen_messages[-1]]
    assert roles_in_second_call == ["system", "user", "assistant", "user"]

    workflow.reset_chat(42)
    assert store.get(42) == []


def test_workflow_enforces_max_tool_step_budget() -> None:
    looping_call = AgentResponse(
        tool_calls=(ToolCall(call_id="loop", name="utc_clock", arguments={}),)
    )
    provider = ScriptedProvider([looping_call, looping_call, looping_call])
    workflow = AgentWorkflow(
        provider=provider,
        tools=build_default_tools(),
        max_tool_steps=2,
    )

    result = asyncio.run(workflow.run_turn(chat_id=99, user_text="Keep calling clock"))
    assert result.exhausted_steps is True
    assert result.tool_invocations == ("utc_clock", "utc_clock")
    assert "maximum tool-execution step budget (2)" in result.reply


def test_local_rule_provider_and_openai_compatible_mock_transport() -> None:
    local_wf = AgentWorkflow(
        provider=LocalRuleProvider(),
        tools=build_default_tools(),
    )
    local_res = asyncio.run(
        local_wf.run_turn(chat_id=7, user_text="stats: hello modular world")
    )
    assert local_res.tool_invocations == ("text_stats",)
    assert '"words": 3' in local_res.reply

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test_token_value"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "mock-gpt"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc-9",
                                    "type": "function",
                                    "function": {
                                        "name": "utc_clock",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    provider = OpenAICompatibleProvider(
        base_url="https://api.example.test/v1",
        api_key="test_token_value",
        model="mock-gpt",
        transport=httpx.MockTransport(handler),
    )
    resp = asyncio.run(
        provider.complete(
            [AgentMessage(role="user", content="What time is it?")],
            build_default_tools().schemas(),
        )
    )
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "utc_clock"
