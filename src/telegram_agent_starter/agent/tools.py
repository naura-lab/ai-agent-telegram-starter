"""Deterministic async tool registry with schema export and error containment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Awaitable, Callable

ToolCallable = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and async handler for a single agent tool."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: ToolCallable

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class ToolRegistry:
    """Container for registering and executing bounded async tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not spec.name.replace("_", "").isalnum():
            raise ValueError(f"Invalid tool name: {spec.name!r}")
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool registration: {spec.name!r}")
        self._tools[spec.name] = spec

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def schemas(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_openai_schema() for name in sorted(self._tools)]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a named tool and serialize its output without leaking stack traces."""
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({"error": f"unknown_tool:{name}"})

        required = spec.parameters_schema.get("required", [])
        missing = [field for field in required if field not in arguments]
        if missing:
            return json.dumps({"error": "missing_required_arguments", "fields": missing})

        try:
            result = await spec.handler(**arguments)
        except Exception as exc:  # noqa: BLE001 - intentional tool boundary containment
            return json.dumps(
                {"error": "tool_execution_failed", "detail": type(exc).__name__}
            )

        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, sort_keys=True)


async def _utc_clock() -> dict[str, str]:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    return {"utc_iso": now.isoformat()}


async def _text_stats(text: str) -> dict[str, int]:
    stripped = text.strip()
    words = stripped.split() if stripped else []
    lines = stripped.splitlines() if stripped else []
    return {
        "characters": len(text),
        "words": len(words),
        "lines": len(lines),
    }


def build_default_tools() -> ToolRegistry:
    """Create the default starter tool registry."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="utc_clock",
            description="Return the current UTC timestamp in ISO-8601 format.",
            parameters_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=_utc_clock,
        )
    )
    registry.register(
        ToolSpec(
            name="text_stats",
            description="Compute character, word, and line counts for an input string.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Input text to inspect."},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
            handler=_text_stats,
        )
    )
    return registry
