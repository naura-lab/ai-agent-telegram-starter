"""Plugin contracts, allowlist access control, and sliding-window rate limiting."""

from __future__ import annotations

from collections import deque
import time
from typing import Callable, Protocol

from telegram import Update
from telegram.ext import Application


class HandlerPlugin(Protocol):
    """Contract implemented by every modular Telegram handler bundle."""

    @property
    def name(self) -> str:
        """Unique plugin identifier."""

    @property
    def commands(self) -> tuple[tuple[str, str], ...]:
        """Exposed (command, description) pairs for /help discovery."""

    def register(self, app: Application) -> None:
        """Attach python-telegram-bot handlers to the Application."""


class PluginRegistry:
    """Ordered registry of pluggable Telegram handler modules."""

    def __init__(self) -> None:
        self._plugins: dict[str, HandlerPlugin] = {}

    def add(self, plugin: HandlerPlugin) -> None:
        if plugin.name in self._plugins:
            raise ValueError(f"Duplicate handler plugin: {plugin.name!r}")
        self._plugins[plugin.name] = plugin

    def all(self) -> tuple[HandlerPlugin, ...]:
        return tuple(self._plugins.values())

    def command_catalog(self) -> list[tuple[str, str]]:
        catalog: list[tuple[str, str]] = []
        for plugin in self._plugins.values():
            catalog.extend(plugin.commands)
        return catalog

    def attach_all(self, app: Application) -> None:
        for plugin in self._plugins.values():
            plugin.register(app)


class RateLimiter:
    """Per-user sliding-window request limiter."""

    def __init__(
        self,
        max_requests: int = 10,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("RateLimiter bounds must be positive.")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._events: dict[int, deque[float]] = {}

    def allow(self, user_id: int) -> bool:
        now = self._clock()
        cutoff = now - self._window_seconds
        bucket = self._events.setdefault(user_id, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._max_requests:
            return False
        bucket.append(now)
        return True


class AccessGuard:
    """Evaluates user allowlist membership and rate-limit budgets."""

    def __init__(
        self,
        *,
        allowed_user_ids: frozenset[int] = frozenset(),
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._allowed = allowed_user_ids
        self._limiter = rate_limiter

    def is_authorized(self, user_id: int | None) -> bool:
        if not self._allowed:
            return True
        if user_id is None:
            return False
        return user_id in self._allowed

    async def verify_update(self, update: Update) -> bool:
        """Return True if update may proceed; emit concise notice and return False otherwise."""
        message = update.effective_message
        user = update.effective_user
        uid = user.id if user else None

        if not self.is_authorized(uid):
            if message is not None:
                await message.reply_text("Access denied for this Telegram user ID.")
            return False

        if self._limiter is not None and uid is not None:
            if not self._limiter.allow(uid):
                if message is not None:
                    await message.reply_text(
                        "Rate limit exceeded. Wait briefly before sending another request."
                    )
                return False

        return True
