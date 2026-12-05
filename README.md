# ai-agent-telegram-starter

Modular async Python boilerplate pairing **`python-telegram-bot` v21+** with a **bounded tool-calling AI agent workflow**. Designed for deterministic offline testing, strict access/rate controls, and clean handler plugin composition without vendor lock-in.

---

## Architecture

```mermaid
flowchart LR
    TG["Telegram Update"] --> AG["AccessGuard & RateLimiter"]
    AG -->|"Authorized"| PR["PluginRegistry"]
    AG -->|"Blocked"| DENY["Safe Notice Reply"]
    PR --> SYS["SystemCommandsPlugin (/start /help /health /reset)"]
    PR --> CHAT["AgentChatPlugin (/ask & Text)"]
    CHAT --> WF["AgentWorkflow (Bounded Loop)"]
    WF <--> MEM["ConversationStore (Per-Chat Ring Buffer)"]
    WF <--> PROV["AgentProvider (LocalRule / OpenAI-Compat HTTP)"]
    WF <--> TR["ToolRegistry (Schema Validation & Containment)"]
```

### Key Engineering Properties

- **Pluggable Handler Architecture:** Commands and message routers implement the `HandlerPlugin` protocol and register cleanly through `PluginRegistry`, automatically populating `/help` discovery.
- **Bounded Agent Loop:** `AgentWorkflow` enforces an explicit `AGENT_MAX_TOOL_STEPS` ceiling, per-turn `asyncio.wait_for` timeouts, and per-chat ring-buffer memory (`ConversationStore`).
- **Provider-Agnostic LLM Adapter:** Ships with a zero-network `LocalRuleProvider` for offline development and an async `OpenAICompatibleProvider` (`httpx.AsyncClient` with `MockTransport` testability) for OpenAI-compatible `/chat/completions` endpoints.
- **Defense-in-Depth Controls:** Optional Telegram user-ID allowlist (`ALLOWED_TELEGRAM_USER_IDS`), sliding-window per-user `RateLimiter`, exception-contained tool execution, and automatic 4096-character message chunking.

---

## Project Layout

```text
ai-agent-telegram-starter/
├── .env.example
├── LICENSE
├── pyproject.toml
├── src/
│   └── telegram_agent_starter/
│       ├── bot.py                 # Application factory & polling entrypoint
│       ├── config.py              # Strict environment parser & Settings dataclass
│       ├── agent/
│       │   ├── base.py            # AgentProvider protocol, Local & HTTP adapters
│       │   ├── tools.py           # ToolSpec, ToolRegistry & built-in async tools
│       │   └── workflow.py        # ConversationStore & bounded tool-calling loop
│       └── handlers/
│           ├── base.py            # HandlerPlugin, PluginRegistry, AccessGuard, RateLimiter
│           ├── system.py          # /start, /help, /health, /reset plugin
│           └── agent_chat.py      # /ask, free-text routing & 4096-char chunker
└── tests/
    ├── test_config.py
    ├── test_handlers.py
    └── test_tools_and_workflow.py
```

---

## Quickstart

### 1. Install

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure

Copy `.env.example` to `.env` and populate your runtime parameters:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TELEGRAM_BOT_TOKEN` | *(required)* | Token issued by `@BotFather` |
| `ALLOWED_TELEGRAM_USER_IDS` | *(empty = public)* | Comma-separated numeric user IDs permitted to interact |
| `AGENT_PROVIDER` | `local` | `local` (offline deterministic) or `openai_compat` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL for OpenAI-compatible chat completions |
| `LLM_API_KEY` | *(required if `openai_compat`)* | Bearer API key for the model endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | Target model identifier |
| `AGENT_MAX_TOOL_STEPS` | `4` | Maximum tool-execution iterations per user turn |
| `AGENT_HISTORY_LIMIT` | `12` | Retained message turns per Telegram chat |
| `AGENT_TIMEOUT_SECONDS` | `30.0` | Timeout per model completion call |
| `RATE_LIMIT_REQUESTS` | `10` | Allowed requests per user within window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60.0` | Sliding rate-limit window duration |

### 3. Run

```bash
telegram-agent-bot
```

---

## Extending Tools & Handler Plugins

Register a custom async tool:

```python
from telegram_agent_starter.agent import ToolSpec, build_default_tools

async def lookup_release(service: str) -> dict[str, str]:
    return {"service": service, "version": "2026.12.1"}

tools = build_default_tools()
tools.register(
    ToolSpec(
        name="lookup_release",
        description="Return current release version for a service.",
        parameters_schema={
            "type": "object",
            "properties": {"service": {"type": "string"}},
            "required": ["service"],
        },
        handler=lookup_release,
    )
)
```

Attach a custom `HandlerPlugin` via `create_application(settings, tools=tools, extra_plugins=[MyPlugin()])`.

---

## Offline Test Suite

All unit and integration tests execute 100% offline using protocol fakes and `httpx.MockTransport`:

```bash
pytest
```

---

## License

MIT — see [LICENSE](./LICENSE).
