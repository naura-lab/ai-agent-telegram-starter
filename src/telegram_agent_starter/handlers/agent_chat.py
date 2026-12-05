"""Agent chat and /ask handler plugin with safe Telegram message chunking."""

from __future__ import annotations

import asyncio
import logging

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from ..agent.workflow import AgentWorkflow
from .base import AccessGuard

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LEN = 4096


def chunk_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LEN) -> list[str]:
    """Split long responses on paragraph/line boundaries within Telegram's 4096-char cap."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not text:
        return [""]
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip("\n")
    if remaining:
        chunks.append(remaining)
    return chunks


class AgentChatPlugin:
    """Routes free-form text and /ask prompts into AgentWorkflow."""

    def __init__(self, *, workflow: AgentWorkflow, guard: AccessGuard) -> None:
        self._workflow = workflow
        self._guard = guard

    @property
    def name(self) -> str:
        return "agent_chat"

    @property
    def commands(self) -> tuple[tuple[str, str], ...]:
        return (("ask", "Run an explicit prompt through the agent workflow"),)

    async def _dispatch_prompt(self, update: Update, prompt: str) -> None:
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None:
            return

        if hasattr(chat, "send_action"):
            try:
                await chat.send_action(action=ChatAction.TYPING)
            except Exception:  # noqa: BLE001 - non-fatal UI hint
                logger.debug("Unable to emit typing action", exc_info=True)

        try:
            result = await self._workflow.run_turn(chat.id, prompt)
        except asyncio.TimeoutError:
            await message.reply_text("Agent request timed out. Try a shorter query.")
            return
        except Exception:  # noqa: BLE001 - prevent raw tracebacks reaching chat
            logger.exception("Unhandled error inside AgentWorkflow")
            await message.reply_text("Internal workflow error while processing request.")
            return

        for part in chunk_telegram_text(result.reply):
            await message.reply_text(part)

    async def ask_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not await self._guard.verify_update(update):
            return
        prompt = " ".join(context.args or []).strip()
        if not prompt:
            if update.effective_message is not None:
                await update.effective_message.reply_text("Usage: /ask <prompt>")
            return
        await self._dispatch_prompt(update, prompt)

    async def text_message(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        del context
        if not await self._guard.verify_update(update):
            return
        if update.effective_message is None or not update.effective_message.text:
            return
        await self._dispatch_prompt(update, update.effective_message.text)

    def register(self, app: Application) -> None:
        app.add_handler(CommandHandler("ask", self.ask_cmd))
        app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self.text_message)
        )
