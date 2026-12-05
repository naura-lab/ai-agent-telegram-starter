"""Environment configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping

from dotenv import load_dotenv


class ConfigError(ValueError):
    """Raised when required runtime configuration is missing or invalid."""


def _parse_user_ids(raw: str) -> frozenset[int]:
    cleaned = raw.strip()
    if not cleaned:
        return frozenset()
    result: set[int] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            uid = int(token)
        except ValueError as exc:
            raise ConfigError(f"Invalid numeric Telegram user ID: {token!r}") from exc
        if uid <= 0:
            raise ConfigError(f"Telegram user ID must be positive: {uid}")
        result.add(uid)
    return frozenset(result)


def _parse_positive_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{key} must be > 0, got {value}")
    return value


def _parse_positive_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{key} must be > 0, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    """Validated runtime configuration for the Telegram agent service."""

    telegram_bot_token: str
    allowed_user_ids: frozenset[int] = frozenset()
    agent_provider: str = "local"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    max_tool_steps: int = 4
    history_limit: int = 12
    timeout_seconds: float = 30.0
    rate_limit_requests: int = 10
    rate_limit_window_seconds: float = 60.0
    system_prompt: str = (
        "You are a concise engineering assistant. Use registered tools when "
        "exact computation or UTC clock inspection is requested."
    )

    @classmethod
    def from_mapping(cls, env: Mapping[str, str]) -> Settings:
        """Construct validated Settings from an environment dictionary."""
        bot_token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not bot_token:
            raise ConfigError("TELEGRAM_BOT_TOKEN is required.")

        provider = env.get("AGENT_PROVIDER", "local").strip().lower() or "local"
        if provider not in {"local", "openai_compat"}:
            raise ConfigError(
                f"AGENT_PROVIDER must be 'local' or 'openai_compat', got {provider!r}"
            )

        llm_api_key = env.get("LLM_API_KEY", "").strip()
        if provider == "openai_compat" and not llm_api_key:
            raise ConfigError("LLM_API_KEY is required when AGENT_PROVIDER='openai_compat'.")

        base_url = env.get("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
        model = env.get("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

        return cls(
            telegram_bot_token=bot_token,
            allowed_user_ids=_parse_user_ids(env.get("ALLOWED_TELEGRAM_USER_IDS", "")),
            agent_provider=provider,
            llm_base_url=base_url,
            llm_api_key=llm_api_key,
            llm_model=model,
            max_tool_steps=_parse_positive_int(env, "AGENT_MAX_TOOL_STEPS", 4),
            history_limit=_parse_positive_int(env, "AGENT_HISTORY_LIMIT", 12),
            timeout_seconds=_parse_positive_float(env, "AGENT_TIMEOUT_SECONDS", 30.0),
            rate_limit_requests=_parse_positive_int(env, "RATE_LIMIT_REQUESTS", 10),
            rate_limit_window_seconds=_parse_positive_float(
                env, "RATE_LIMIT_WINDOW_SECONDS", 60.0
            ),
        )

    @classmethod
    def from_env(cls, dotenv_path: str | None = None) -> Settings:
        """Load optional .env file and construct validated Settings."""
        load_dotenv(dotenv_path=dotenv_path, override=False)
        return cls.from_mapping(os.environ)
