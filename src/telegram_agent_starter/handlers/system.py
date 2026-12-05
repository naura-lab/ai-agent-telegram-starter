"""System lifecycle commands (/start, /help, /health, /reset)."""

from __future__ import annotations

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

from ..agent.workflow import AgentWorkflow
from .base import AccessGuard, PluginRegistry


class SystemCommandsPlugin:
    """Built-in operational commands for session control and diagnostics."""

    def __init__(
        self,
        *,
        workflow: AgentWorkflow,
        guard: AccessGuard,
        registry: PluginRegistry,
        provider_name: str = "local",
    ) -> None:
        self._workflow = workflow
        self._guard = guard
        self._registry = registry
        self._provider_name = provider_name

    @property
    def name(self) -> str:
        return "system_commands"

    @property
    def commands(self) -> tuple[tuple[str, str], ...]:
        return (
            ("start", "Initialize session and display overview"),
            ("help", "List registered commands and active tools"),
            ("health", "Report runtime provider and tool status"),
            ("reset", "Clear conversation memory for this chat"),
        )

    async def start_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        del context
        if not await self._guard.verify_update(update):
            return
        if update.effective_message is None:
            return
        await update.effective_message.reply_text(
            "Agent workflow active. Send a message or run /help to inspect available commands."
        )

    async def help_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        del context
        if not await self._guard.verify_update(update):
            return
        if update.effective_message is None:
            return
        cmd_lines = [
            f"/{cmd} — {desc}" for cmd, desc in self._registry.command_catalog()
        ]
        tools = ", ".join(self._workflow.tools.names()) or "none"
        text = "Commands:\n" + "\n".join(cmd_lines) + f"\n\nRegistered tools: {tools}"
        await update.effective_message.reply_text(text)

    async def health_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        del context
        if not await self._guard.verify_update(update):
            return
        if update.effective_message is None:
            return
        tool_count = len(self._workflow.tools.names())
        await update.effective_message.reply_text(
            f"status=ok provider={self._provider_name} tools={tool_count}"
        )

    async def reset_cmd(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        del context
        if not await self._guard.verify_update(update):
            return
        chat = update.effective_chat
        if chat is not None:
            self._workflow.reset_chat(chat.id)
        if update.effective_message is not None:
            await update.effective_message.reply_text("Conversation context cleared.")

    def register(self, app: Application) -> None:
        app.add_handler(CommandHandler("start", self.start_cmd))
        app.add_handler(CommandHandler("help", self.help_cmd))
        app.add_handler(CommandHandler("health", self.health_cmd))
        app.add_handler(CommandHandler("reset", self.reset_cmd))
