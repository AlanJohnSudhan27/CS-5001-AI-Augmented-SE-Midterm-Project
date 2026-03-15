"""Live integration tests for OpenAI provider. Requires OPENAI_API_KEY."""

from __future__ import annotations

import os

import pytest

from agentlite import Agent, OpenAIProvider, tool

pytestmark = pytest.mark.integration


@tool
def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: First number.
        b: Second number.
    """
    return a + b


@pytest.fixture
def openai_provider() -> OpenAIProvider:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set")
    return OpenAIProvider(model="gpt-4o-mini", api_key=api_key)


def test_simple_chat(openai_provider: OpenAIProvider) -> None:
    agent = Agent(openai_provider, system_prompt="Reply with just the answer.")
    result = agent.run("What is 1+1?")
    assert "2" in result


def test_tool_calling(openai_provider: OpenAIProvider) -> None:
    agent = Agent(
        openai_provider,
        system_prompt="Use the add tool to answer math questions. Reply with just the number.",
        tools=[add],
    )
    result = agent.run("What is 15 + 27?")
    assert "42" in result
