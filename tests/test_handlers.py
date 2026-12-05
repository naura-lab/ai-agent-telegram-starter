"""Offline tests for pluggable handlers, AccessGuard, RateLimiter, and Application factory."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from telegram.ext import Application

from telegram_agent_starter.agent import AgentWorkflow, LocalRuleProvider, build_default_tools
from telegram_agent_starter.bot import create_application
from telegram_agent_starter.config import Settings
from telegram_agent_starter.handlers import (
    AccessGuard,
    AgentChatPlugin,
    PluginRegistry,
    RateLimiter,
    SystemCommandsPlugin,
    chunk_telegram_text,
)


@dataclass
class FakeUser:
    id: int


@dataclass
class FakeChat:
    id: int
    actions: list[str] = field(default_factory=list)

    async def send_action(self, action: str) -> None:
        self.actions.append(str(action))


@dataclass
class FakeMessage:
    text: str = ""
    replies: list[str] = field(default_factory=list)

    async def reply_text(self, text: str) -> None:
        self.replies.append(text)


@dataclass
class FakeUpdate:
    effective_user: FakeUser | None
    effective_chat: FakeChat | None
    effective_message: FakeMessage | None


@dataclass
class FakeContext:
    args: list[str] = field(default_factory=list)


def test_rate_limiter_sliding_window() -> None:
    now = [100.0]
    limiter = RateLimiter(max_requests=2, window_seconds=10.0, clock=lambda: now[0])

    assert limiter.allow(1) is True
    assert limiter.allow(1) is True
    assert limiter.allow(1) is False
    # Different user has independent quota
    assert limiter.allow(2) is True

    now[0] = 111.0
    assert limiter.allow(1) is True


def test_chunk_telegram_text_respects_boundaries() -> None:
    text = ("line-alpha\n" * 6) + "tail"
    chunks = chunk_telegram_text(text, limit=25)
    assert all(len(c) <= 25 for c in chunks)
    assert "\n".join(chunks) == text


def test_access_guard_and_plugins_offline_flow() -> None:
    workflow = AgentWorkflow(
        provider=LocalRuleProvider(),
        tools=build_default_tools(),
    )
    guard = AccessGuard(
        allowed_user_ids=frozenset({500}),
        rate_limiter=RateLimiter(max_requests=3, window_seconds=60.0),
    )
    registry = PluginRegistry()
    sys_plugin = SystemCommandsPlugin(
        workflow=workflow,
        guard=guard,
        registry=registry,
        provider_name="local",
    )
    chat_plugin = AgentChatPlugin(workflow=workflow, guard=guard)
    registry.add(sys_plugin)
    registry.add(chat_plugin)

    # Unauthorized user is blocked cleanly
    denied_msg = FakeMessage(text="/start")
    denied_update: Any = FakeUpdate(
        effective_user=FakeUser(id=999),
        effective_chat=FakeChat(id=999),
        effective_message=denied_msg,
    )
    asyncio.run(sys_plugin.start_cmd(denied_update, FakeContext()))  # type: ignore[arg-type]
    assert denied_msg.replies == ["Access denied for this Telegram user ID."]

    # Authorized user executes /help and /ask
    help_msg = FakeMessage(text="/help")
    auth_chat = FakeChat(id=500)
    help_update: Any = FakeUpdate(
        effective_user=FakeUser(id=500),
        effective_chat=auth_chat,
        effective_message=help_msg,
    )
    asyncio.run(sys_plugin.help_cmd(help_update, FakeContext()))  # type: ignore[arg-type]
    assert "/ask" in help_msg.replies[0]
    assert "text_stats" in help_msg.replies[0]

    ask_msg = FakeMessage(text="/ask")
    ask_update: Any = FakeUpdate(
        effective_user=FakeUser(id=500),
        effective_chat=auth_chat,
        effective_message=ask_msg,
    )
    asyncio.run(
        chat_plugin.ask_cmd(
            ask_update,
            FakeContext(args=["stats:", "clean", "async", "design"]),  # type: ignore[arg-type]
        )
    )
    assert len(auth_chat.actions) == 1
    assert '"words": 3' in ask_msg.replies[0]


def test_create_application_wires_ptb_v21_handlers_offline() -> None:
    settings = Settings.from_mapping(
        {"TELEGRAM_BOT_TOKEN": "12345:offline_test_token_not_secret"}
    )
    app = create_application(settings)
    assert isinstance(app, Application)
    assert "workflow" in app.bot_data
    assert "plugin_registry" in app.bot_data
    # Group 0 holds the 4 system CommandHandlers + 1 /ask CommandHandler + 1 MessageHandler
    assert len(app.handlers[0]) == 6
