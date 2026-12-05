"""Offline unit tests for environment configuration validation."""

from __future__ import annotations

import pytest

from telegram_agent_starter.config import ConfigError, Settings


def test_settings_from_minimal_local_mapping() -> None:
    settings = Settings.from_mapping({"TELEGRAM_BOT_TOKEN": "bot_placeholder_token"})
    assert settings.telegram_bot_token == "bot_placeholder_token"
    assert settings.agent_provider == "local"
    assert settings.allowed_user_ids == frozenset()
    assert settings.max_tool_steps == 4


def test_settings_parses_allowlist_and_custom_bounds() -> None:
    settings = Settings.from_mapping(
        {
            "TELEGRAM_BOT_TOKEN": "bot_placeholder_token",
            "ALLOWED_TELEGRAM_USER_IDS": " 101, 202 ,303 ",
            "AGENT_PROVIDER": "openai_compat",
            "LLM_API_KEY": "placeholder_provider_secret",
            "LLM_BASE_URL": "https://llm.example.internal/v1/",
            "LLM_MODEL": "qwen-coder",
            "AGENT_MAX_TOOL_STEPS": "6",
            "AGENT_HISTORY_LIMIT": "20",
            "AGENT_TIMEOUT_SECONDS": "15.5",
            "RATE_LIMIT_REQUESTS": "5",
            "RATE_LIMIT_WINDOW_SECONDS": "30",
        }
    )
    assert settings.allowed_user_ids == frozenset({101, 202, 303})
    assert settings.agent_provider == "openai_compat"
    assert settings.llm_base_url == "https://llm.example.internal/v1"
    assert settings.llm_model == "qwen-coder"
    assert settings.max_tool_steps == 6
    assert settings.history_limit == 20
    assert settings.timeout_seconds == 15.5
    assert settings.rate_limit_requests == 5
    assert settings.rate_limit_window_seconds == 30.0


@pytest.mark.parametrize(
    "bad_env,match_fragment",
    [
        ({}, "TELEGRAM_BOT_TOKEN is required"),
        (
            {"TELEGRAM_BOT_TOKEN": "tok", "AGENT_PROVIDER": "unknown"},
            "AGENT_PROVIDER must be",
        ),
        (
            {"TELEGRAM_BOT_TOKEN": "tok", "AGENT_PROVIDER": "openai_compat"},
            "LLM_API_KEY is required",
        ),
        (
            {"TELEGRAM_BOT_TOKEN": "tok", "ALLOWED_TELEGRAM_USER_IDS": "101,abc"},
            "Invalid numeric Telegram user ID",
        ),
        (
            {"TELEGRAM_BOT_TOKEN": "tok", "ALLOWED_TELEGRAM_USER_IDS": "-7"},
            "must be positive",
        ),
        (
            {"TELEGRAM_BOT_TOKEN": "tok", "AGENT_MAX_TOOL_STEPS": "0"},
            "AGENT_MAX_TOOL_STEPS must be > 0",
        ),
    ],
)
def test_settings_rejects_invalid_inputs(
    bad_env: dict[str, str], match_fragment: str
) -> None:
    with pytest.raises(ConfigError, match=match_fragment):
        Settings.from_mapping(bad_env)
