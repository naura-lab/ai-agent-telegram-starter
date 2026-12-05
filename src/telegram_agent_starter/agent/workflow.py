"""Stateful conversation memory and bounded tool-calling workflow loop."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass

from .base import AgentMessage, AgentProvider
from .tools import ToolRegistry


class ConversationStore:
    """In-memory bounded message history keyed by Telegram chat ID."""

    def __init__(self, max_messages: int = 12) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2")
        self._max_messages = max_messages
        self._chats: dict[int, deque[AgentMessage]] = {}

    def get(self, chat_id: int) -> list[AgentMessage]:
        bucket = self._chats.get(chat_id)
        return list(bucket) if bucket else []

    def append(self, chat_id: int, message: AgentMessage) -> None:
        bucket = self._chats.setdefault(chat_id, deque(maxlen=self._max_messages))
        bucket.append(message)

    def clear(self, chat_id: int) -> None:
        self._chats.pop(chat_id, None)


@dataclass(frozen=True)
class WorkflowResult:
    """Outcome of a single user turn processed by AgentWorkflow."""

    reply: str
    tool_invocations: tuple[str, ...] = ()
    exhausted_steps: bool = False


class AgentWorkflow:
    """Coordinates system prompt, per-chat history, model calls, and tool execution."""

    def __init__(
        self,
        *,
        provider: AgentProvider,
        tools: ToolRegistry,
        store: ConversationStore | None = None,
        system_prompt: str = "You are a concise engineering assistant.",
        max_tool_steps: int = 4,
        timeout_seconds: float = 30.0,
    ) -> None:
        if max_tool_steps < 1:
            raise ValueError("max_tool_steps must be >= 1")
        self._provider = provider
        self._tools = tools
        self._store = store or ConversationStore()
        self._system_prompt = system_prompt
        self._max_tool_steps = max_tool_steps
        self._timeout_seconds = timeout_seconds

    @property
    def tools(self) -> ToolRegistry:
        return self._tools

    def reset_chat(self, chat_id: int) -> None:
        self._store.clear(chat_id)

    async def run_turn(self, chat_id: int, user_text: str) -> WorkflowResult:
        """Process a single user message through bounded agent/tool steps."""
        cleaned = user_text.strip()
        if not cleaned:
            return WorkflowResult(reply="Empty input ignored.")

        working: list[AgentMessage] = [
            AgentMessage(role="system", content=self._system_prompt),
            *self._store.get(chat_id),
            AgentMessage(role="user", content=cleaned),
        ]
        invoked_tools: list[str] = []
        schemas = self._tools.schemas()

        for _ in range(self._max_tool_steps):
            response = await asyncio.wait_for(
                self._provider.complete(working, schemas),
                timeout=self._timeout_seconds,
            )

            if not response.tool_calls:
                final_text = response.content.strip() or "Done."
                self._store.append(chat_id, AgentMessage(role="user", content=cleaned))
                self._store.append(
                    chat_id, AgentMessage(role="assistant", content=final_text)
                )
                return WorkflowResult(
                    reply=final_text,
                    tool_invocations=tuple(invoked_tools),
                    exhausted_steps=False,
                )

            working.append(
                AgentMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )
            for call in response.tool_calls:
                invoked_tools.append(call.name)
                output = await self._tools.execute(call.name, call.arguments)
                working.append(
                    AgentMessage(
                        role="tool",
                        content=output,
                        tool_call_id=call.call_id,
                        name=call.name,
                    )
                )

        fallback = (
            "Stopped after reaching the maximum tool-execution step budget "
            f"({self._max_tool_steps})."
        )
        self._store.append(chat_id, AgentMessage(role="user", content=cleaned))
        self._store.append(chat_id, AgentMessage(role="assistant", content=fallback))
        return WorkflowResult(
            reply=fallback,
            tool_invocations=tuple(invoked_tools),
            exhausted_steps=True,
        )
