"""Application factory and CLI entrypoint for python-telegram-bot v21+."""

from __future__ import annotations

import logging
from typing import Iterable

from telegram.ext import Application, ContextTypes

from .agent import (
    AgentProvider,
    AgentWorkflow,
    ConversationStore,
    LocalRuleProvider,
    OpenAICompatibleProvider,
    ToolRegistry,
    build_default_tools,
)
from .config import ConfigError, Settings
from .handlers import (
    AccessGuard,
    AgentChatPlugin,
    HandlerPlugin,
    PluginRegistry,
    RateLimiter,
    SystemCommandsPlugin,
)

logger = logging.getLogger(__name__)


def build_provider(settings: Settings) -> AgentProvider:
    """Instantiate the configured LLM or local deterministic provider."""
    if settings.agent_provider == "openai_compat":
        return OpenAICompatibleProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.timeout_seconds,
        )
    return LocalRuleProvider()


async def _error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Telegram update error on %r: %s", update, context.error)


def create_application(
    settings: Settings,
    *,
    provider: AgentProvider | None = None,
    tools: ToolRegistry | None = None,
    extra_plugins: Iterable[HandlerPlugin] = (),
) -> Application:
    """Wire workflow, guards, and handler plugins into a Telegram Application."""
    active_provider = provider or build_provider(settings)
    active_tools = tools or build_default_tools()
    workflow = AgentWorkflow(
        provider=active_provider,
        tools=active_tools,
        store=ConversationStore(max_messages=settings.history_limit),
        system_prompt=settings.system_prompt,
        max_tool_steps=settings.max_tool_steps,
        timeout_seconds=settings.timeout_seconds,
    )
    guard = AccessGuard(
        allowed_user_ids=settings.allowed_user_ids,
        rate_limiter=RateLimiter(
            max_requests=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
        ),
    )

    registry = PluginRegistry()
    registry.add(
        SystemCommandsPlugin(
            workflow=workflow,
            guard=guard,
            registry=registry,
            provider_name=settings.agent_provider,
        )
    )
    for plugin in extra_plugins:
        registry.add(plugin)
    registry.add(AgentChatPlugin(workflow=workflow, guard=guard))

    app = Application.builder().token(settings.telegram_bot_token).build()
    registry.attach_all(app)
    app.add_error_handler(_error_handler)
    app.bot_data["workflow"] = workflow
    app.bot_data["plugin_registry"] = registry
    return app


def main() -> int:
    """Start long-polling Telegram agent service."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        logger.error("Configuration error: %s", exc)
        return 2

    app = create_application(settings)
    app.run_polling(drop_pending_updates=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
