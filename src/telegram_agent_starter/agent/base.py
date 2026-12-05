"""Provider protocol and local/HTTP LLM implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Protocol, Sequence

import httpx


@dataclass(frozen=True)
class ToolCall:
    """Structured tool invocation requested by an agent model."""

    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AgentMessage:
    """Single message turn inside a conversation context."""

    role: str
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class AgentResponse:
    """Normalized model completion response."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)


class AgentProvider(Protocol):
    """Protocol implemented by deterministic fakes or remote LLM clients."""

    async def complete(
        self,
        messages: Sequence[AgentMessage],
        tools_schema: Sequence[dict[str, Any]],
    ) -> AgentResponse:
        """Generate the next assistant turn or tool call batch."""


class LocalRuleProvider:
    """Deterministic offline provider useful for local verification and smoke runs."""

    async def complete(
        self,
        messages: Sequence[AgentMessage],
        tools_schema: Sequence[dict[str, Any]],
    ) -> AgentResponse:
        if not messages:
            return AgentResponse(content="Ready.")

        last = messages[-1]
        if last.role == "tool":
            return AgentResponse(
                content=f"[{last.name or 'tool'}] {last.content}"
            )

        available = {
            spec.get("function", {}).get("name")
            for spec in tools_schema
            if isinstance(spec, dict)
        }
        prompt = last.content.strip()
        lowered = prompt.lower()

        if "time" in lowered or "utc" in lowered or "clock" in lowered:
            if "utc_clock" in available:
                return AgentResponse(
                    tool_calls=(
                        ToolCall(
                            call_id="local-call-utc",
                            name="utc_clock",
                            arguments={},
                        ),
                    )
                )

        if lowered.startswith("stats:") and "text_stats" in available:
            payload = prompt.split(":", 1)[1].strip()
            return AgentResponse(
                tool_calls=(
                    ToolCall(
                        call_id="local-call-stats",
                        name="text_stats",
                        arguments={"text": payload},
                    ),
                )
            )

        return AgentResponse(
            content=(
                f"Processed message ({len(prompt.split())} words). "
                "Prefix with 'stats: <text>' or ask for 'utc time' to trigger tools."
            )
        )


class OpenAICompatibleProvider:
    """Async adapter for OpenAI-compatible /chat/completions HTTP endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._transport = transport

    @staticmethod
    def _serialize_message(msg: AgentMessage) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in msg.tool_calls
            ]
        if msg.tool_call_id:
            payload["tool_call_id"] = msg.tool_call_id
        if msg.name:
            payload["name"] = msg.name
        return payload

    async def complete(
        self,
        messages: Sequence[AgentMessage],
        tools_schema: Sequence[dict[str, Any]],
    ) -> AgentResponse:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [self._serialize_message(m) for m in messages],
        }
        if tools_schema:
            body["tools"] = list(tools_schema)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers=headers,
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]
        content = choice.get("content") or ""
        raw_calls = choice.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        for idx, item in enumerate(raw_calls):
            fn = item.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            parsed_calls.append(
                ToolCall(
                    call_id=item.get("id") or f"call-{idx}",
                    name=fn.get("name", ""),
                    arguments=args,
                )
            )
        return AgentResponse(content=content, tool_calls=tuple(parsed_calls))
