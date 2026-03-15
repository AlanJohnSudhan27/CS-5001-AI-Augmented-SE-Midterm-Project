# agentlite

A lightweight, type-safe Python framework for building LLM agents with tool calling across multiple providers. Write your tools once as plain Python functions — agentlite handles schema generation, provider translation, and the full agent loop automatically.

---

## Features

- **Unified provider interface** — swap between Gemini, Groq, OpenAI, and Ollama with one line of code
- **Automatic tool schema generation** — decorating a function with `@tool` inspects its type hints and docstring to build the JSON schema; no manual schema writing required
- **Full agent loop** — the agent calls tools, feeds results back to the model, and repeats until the model responds with text
- **Usage tracking** — cumulative token counts and cost estimates across all provider calls
- **Streaming support** — `run_stream()` yields tokens as they arrive for real-time output
- **Provider factory** — `create_provider()` auto-detects available API keys and creates the right provider
- **Type-safe** — frozen dataclasses for all message types; structural `Protocol` for providers so third-party backends can be added without inheriting from the framework
- **Minimal dependencies** — `openai`, `httpx`, `google-genai`, `groq`, `python-dotenv`

---

## Supported Providers

| Provider | Class | Free Tier | Tool Calling | Notes |
|----------|-------|-----------|-------------|-------|
| Google Gemini | `GeminiProvider` | Yes (generous) | Full | Recommended cloud provider |
| Groq | `GroqProvider` | Yes (rate-limited) | Full | Very fast inference |
| Ollama | `OllamaProvider` | Unlimited (local) | Supported | Requires local install |
| OpenAI | `OpenAIProvider` | No | Full | Paid account required |

---

## Project Structure

```
Midterm Project/
├── .env                        # API keys (never committed)
├── .gitignore
├── pyproject.toml              # Package metadata and dependencies
├── pyrightconfig.json          # VSCode/Pylance import resolution
│
├── src/
│   └── agentlite/
│       ├── __init__.py         # Public API exports
│       ├── agent.py            # Core Agent class and tool-calling loop
│       ├── costs.py            # Per-model token cost estimation
│       ├── errors.py           # Exception hierarchy
│       ├── factory.py          # Provider factory with auto-detection
│       ├── provider.py         # Provider Protocol (structural typing)
│       ├── tools.py            # @tool decorator and JSON schema generation
│       ├── types.py            # Message, ToolCall, ToolSpec, Role, Usage
│       └── providers/
│           ├── gemini.py       # Google Gemini (google-genai SDK)
│           ├── groq.py         # Groq (groq SDK, OpenAI-compatible)
│           ├── ollama.py       # Ollama (httpx, local models)
│           └── openai.py       # OpenAI (openai SDK)
│
├── researcher/                 # Multi-provider literature researcher demo
│   ├── __init__.py             # Package exports
│   ├── __main__.py             # python -m researcher entry point
│   ├── agents.py               # Agent factories (planner, analyzer, writer, critic)
│   ├── cli.py                  # CLI argument parsing
│   ├── image.py                # Topic image generation via Gemini
│   ├── pipeline.py             # 5-phase research orchestrator
│   ├── tools.py                # arXiv search and fetch tools
│   └── ui.py                   # Colored terminal output
│
└── tests/
    ├── test_agent.py           # Agent loop tests (mocked provider)
    ├── test_factory.py         # Provider factory tests
    ├── test_streaming.py       # Streaming tests
    ├── test_tools.py           # Schema generation and @tool decorator
    ├── test_types.py           # Message type tests
    ├── test_usage.py           # Usage tracking and cost estimation
    ├── test_provider_gemini.py
    ├── test_provider_groq.py
    ├── test_provider_ollama.py
    ├── test_provider_openai.py
    └── integration/
        ├── test_openai_live.py # Live OpenAI tests (skipped by default)
        └── test_ollama_live.py # Live Ollama tests (skipped by default)
```

---

## Setup

### 1. Prerequisites

- Python 3.10 or higher
- [Ollama](https://ollama.com) (optional — only needed for local model support)

### 2. Clone and create a virtual environment

```powershell
git clone <your-repo-url>
cd "Midterm Project"

python -m venv .venv

# Activate (PowerShell)
.venv\Scripts\Activate.ps1

# Activate (Command Prompt)
.venv\Scripts\activate.bat
```

> **PowerShell note:** If activation is blocked, run once:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Install dependencies

```powershell
pip install -e ".[dev]"
```

This installs the `agentlite` package in editable mode along with all provider SDKs and development tools.

### 4. Configure API keys

Copy the `.env` file and fill in your keys:

```
GEMINI_API_KEY=your-gemini-api-key-here
GROQ_API_KEY=your-groq-api-key-here
OPENAI_API_KEY=your-openai-api-key-here   # optional
```

**Where to get free API keys:**

| Provider | URL |
|----------|-----|
| Google Gemini | https://aistudio.google.com/apikey |
| Groq | https://console.groq.com/keys |

The `.env` file is listed in `.gitignore` and will never be committed.

---

## Quick Start

### Basic usage

```python
from dotenv import load_dotenv
load_dotenv()

from agentlite import Agent, GeminiProvider, tool

@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get the current weather for a city.

    Args:
        city: The city name.
        unit: Temperature unit (celsius or fahrenheit).
    """
    return f"22 degrees {unit} in {city}"

agent = Agent(
    provider=GeminiProvider(model="gemini-2.5-flash"),
    system_prompt="You are a helpful assistant.",
    tools=[get_weather],
)

response = agent.run("What's the weather in Tokyo?")
print(response)
```

### Provider factory (auto-detects API keys)

```python
from agentlite import Agent, create_provider

# Auto-detect: tries GEMINI_API_KEY, then GROQ_API_KEY, then OPENAI_API_KEY
provider = create_provider()

# Or specify by name
provider = create_provider("groq", model="llama-3.3-70b-versatile")

agent = Agent(provider=provider, system_prompt="You are helpful.")
```

### Swap providers with no other changes

```python
from agentlite import GroqProvider, OllamaProvider, OpenAIProvider

# Groq (free, fast)
agent = Agent(provider=GroqProvider(model="llama-3.3-70b-versatile"), tools=[get_weather])

# Ollama (local, unlimited)
agent = Agent(provider=OllamaProvider(model="llama3.2:3b"), tools=[get_weather])

# OpenAI (paid)
agent = Agent(provider=OpenAIProvider(model="gpt-4o"), tools=[get_weather])
```

### Usage tracking

```python
agent.run("What's the weather in Tokyo?")

print(agent.last_usage)   # Usage for the most recent provider call
print(agent.total_usage)  # Cumulative usage across all calls
# Usage(prompt_tokens=42, completion_tokens=18, total_tokens=60, estimated_cost=0.00003)
```

### Streaming

```python
for chunk in agent.run_stream("Tell me about Tokyo"):
    print(chunk, end="", flush=True)
```

---

## The `@tool` Decorator

The `@tool` decorator inspects the function's type annotations and Google-style docstring to automatically build the JSON schema sent to the LLM. No manual schema writing needed.

```python
from agentlite import tool
from typing import Literal, Optional

@tool
def search_database(
    query: str,
    table: Literal["users", "orders", "products"],
    limit: int = 10,
    include_archived: Optional[bool] = None,
) -> list[dict]:
    """Search a database table.

    Args:
        query: SQL WHERE clause or keyword search.
        table: Table to search.
        limit: Maximum rows to return.
        include_archived: Whether to include archived rows.
    """
    ...
```

**Supported type annotations:**

| Python type | JSON Schema |
|-------------|-------------|
| `str` | `{"type": "string"}` |
| `int` | `{"type": "integer"}` |
| `float` | `{"type": "number"}` |
| `bool` | `{"type": "boolean"}` |
| `list[str]` | `{"type": "array", "items": {"type": "string"}}` |
| `dict[str, int]` | `{"type": "object", "additionalProperties": {"type": "integer"}}` |
| `Optional[str]` | `{"type": "string", "nullable": true}` |
| `Literal["a", "b"]` | `{"type": "string", "enum": ["a", "b"]}` |

You can also override the name or description:

```python
@tool(name="weather_lookup", description="Custom description")
def get_weather(city: str) -> str: ...
```

---

## The Agent Loop

When you call `agent.run(message)`, the following loop runs automatically:

```
1. Append user message to history
2. Call provider.chat(history, tool_specs)
3. If response has no tool calls -> return response text (done)
4. For each tool call:
      - Look up function by name
      - Execute with provided arguments
      - If tool raises an exception, send error JSON back to LLM
      - Append tool result to history
5. Go to step 2
6. If loop count exceeds max_iterations -> raise MaxIterationsError
```

### Agent configuration options

```python
agent = Agent(
    provider=GeminiProvider(),
    system_prompt="You are a helpful assistant.",
    tools=[search_papers, fetch_paper_details],
    max_iterations=10,   # prevent infinite loops (default: 10)
    temperature=0.3,     # passed to every provider call
    max_tokens=2048,     # optional token limit
)

# Multi-turn conversation
agent.run("First question")
agent.run("Follow-up question")  # history is preserved

# Clear history (keeps system prompt and tools)
agent.reset()

# Inspect conversation history
for msg in agent.history:
    print(msg.role, msg.content)
```

---

## Literature Researcher Demo

The `researcher/` package demonstrates a 5-phase multi-provider pipeline that searches arXiv for academic papers and produces a polished research report with AI-generated illustrations.

### Pipeline Phases

```
User Query
    |
    v
+----------------------------------+
|  Phase 1: Plan + Search (Gemini) |
|  Tools: search_papers,           |
|         fetch_paper_details      |
|  Output: raw paper data          |
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  Phase 2: Extract + Analyze      |
|  Provider: Groq                  |
|  Output: structured analysis     |
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  Phase 3: Write Draft (Groq)     |
|  Output: polished markdown       |
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  Phase 4: Critique + Improve     |
|  Provider: Groq                  |
|  Output: revised report          |
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  Phase 5: Image + Finalize       |
|  Gemini image generation         |
|  Output: final report + image    |
+----------------------------------+
```

### Usage

```powershell
# Basic usage (Gemini plans, Groq writes + critiques, Gemini generates image)
python -m researcher "transformer architectures"

# Save report to a file
python -m researcher "reinforcement learning" --output findings.md

# Change providers for any phase
python -m researcher "quantum computing" --planner groq --critic gemini

# Use a specific model
python -m researcher "deep learning" --planner-model gemini-2.5-flash

# Skip image generation
python -m researcher "LLM agents" --no-image

# Verbose logging (shows arXiv queries, token counts, etc.)
python -m researcher "neural networks" --verbose
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--output`, `-o` | stdout | Save report to file |
| `--planner` | `gemini` | Provider for Phase 1 (search) |
| `--writer` | `groq` | Provider for Phases 2-3 (analysis, writing) |
| `--critic` | `groq` | Provider for Phase 4 (critique) |
| `--planner-model` | | Override model for planner |
| `--writer-model` | | Override model for writer |
| `--critic-model` | | Override model for critic |
| `--no-image` | | Skip AI image generation |
| `--verbose`, `-v` | | Show detailed logging |

### Output

The pipeline produces a structured markdown report with:
- Overview of the research landscape
- Key papers with full metadata (authors, dates, arXiv URLs)
- Cross-cutting themes and trends
- Research gaps and future directions
- Numbered references with full URLs
- AI-generated topic illustration (with citation noting it was generated by Gemini)

---

## Adding a New Provider

Implement `chat()` and `achat()` methods that accept and return the unified `Message` type:

```python
from agentlite.types import Message, ToolSpec

class MyProvider:
    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        # translate messages to your API format, call API, parse response
        ...

    async def achat(self, ...) -> Message:
        ...
```

No inheritance required — the `Provider` Protocol uses structural typing, so any class with these two methods works automatically.

---

## Running Tests

```powershell
# Run all unit tests (no API keys needed)
python -m pytest tests/ -m "not integration"

# Run with output
python -m pytest tests/ -m "not integration" -v

# Run live integration tests (requires API keys and/or Ollama)
python -m pytest tests/integration/ -m integration
```

**102 unit tests** covering:
- Schema generation for all supported type annotations
- `@tool` decorator behavior
- Agent loop (no tool calls, single tool call, multi-step, error handling, max iterations)
- Usage tracking and cost estimation
- Streaming (`run_stream()` with and without tools)
- Provider factory (auto-detection, name-based creation, model overrides)
- Message format conversion for all four providers

---

## Architecture Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Provider interface | `typing.Protocol` (structural) | Third-party providers work without importing the framework |
| Message types | Frozen `dataclasses` | Immutable history; no Pydantic dependency |
| Tool registration | `@tool` decorator + `register_tool()` | Zero boilerplate for most cases; fallback for third-party functions |
| Sync/Async | Both (`run` / `arun`) | All provider SDKs support both |
| Tool errors | Catch, send as tool result | LLM can self-correct; loop never crashes on a bad tool call |
| Usage tracking | `Usage` dataclass with `__add__` | Cumulative tracking across multi-step tool calls |
| Provider factory | Lazy imports + env var detection | Only loads the SDK you use; zero-config for single-provider setups |
| arXiv API | Direct HTTPS via `httpx` | Free, no key required; `httpx` is already a dependency |
| Research pipeline | 5-phase with separate agents | Each phase has a focused prompt; providers can be mixed per phase |
