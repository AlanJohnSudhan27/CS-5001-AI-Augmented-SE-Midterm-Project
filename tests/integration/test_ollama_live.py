"""Live integration tests for Ollama provider. Requires Ollama running locally."""

from __future__ import annotations

import pytest

from agentlite import Agent, OllamaProvider, tool

pytestmark = pytest.mark.integration


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers.

    Args:
        a: First number.
        b: Second number.
    """
    return a * b


@pytest.fixture
def ollama_provider() -> OllamaProvider:
    try:
        import httpx

        resp = httpx.get("http://localhost:11434/api/tags", timeout=5)
        resp.raise_for_status()
    except Exception:
        pytest.skip("Ollama not available at localhost:11434")
    return OllamaProvider(model="llama3.1")


def test_simple_chat(ollama_provider: OllamaProvider) -> None:
    agent = Agent(ollama_provider, system_prompt="Reply with just the answer.")
    result = agent.run("What is 1+1?")
    assert "2" in result


def test_tool_calling(ollama_provider: OllamaProvider) -> None:
    agent = Agent(
        ollama_provider,
        system_prompt="Use the multiply tool to answer. Reply with just the number.",
        tools=[multiply],
    )
    result = agent.run("What is 6 times 7?")
    assert "42" in result
