"""Tests for agentlite.agent — the core agent loop."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentlite.agent import Agent
from agentlite.errors import MaxIterationsError
from agentlite.tools import tool
from agentlite.types import Message, ToolCall


@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get current weather for a city.

    Args:
        city: The city name.
        unit: Temperature unit.
    """
    return f"22 degrees {unit} in {city}"


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: First number.
        b: Second number.
    """
    return a + b


@tool
def failing_tool(x: str) -> str:
    """A tool that always fails."""
    raise ValueError("Something went wrong")


class TestAgentInit:
    def test_system_prompt_in_history(self) -> None:
        provider = MagicMock()
        agent = Agent(provider, system_prompt="Be helpful.")
        assert len(agent.history) == 1
        assert agent.history[0].content == "Be helpful."

    def test_no_system_prompt(self) -> None:
        provider = MagicMock()
        agent = Agent(provider)
        assert len(agent.history) == 0

    def test_tools_registered(self) -> None:
        provider = MagicMock()
        agent = Agent(provider, tools=[get_weather])
        assert "get_weather" in agent._tools
        assert len(agent._tool_specs) == 1

    def test_register_plain_function(self) -> None:
        def plain_fn(x: str) -> str:
            """A plain function."""
            return x

        provider = MagicMock()
        agent = Agent(provider)
        agent.register_tool(plain_fn)
        assert "plain_fn" in agent._tools


class TestAgentRun:
    def test_simple_text_response(self) -> None:
        provider = MagicMock()
        provider.chat.return_value = Message.assistant("Hello!")

        agent = Agent(provider)
        result = agent.run("Hi")

        assert result == "Hello!"
        assert len(agent.history) == 2  # user + assistant

    def test_single_tool_call(self) -> None:
        provider = MagicMock()
        # First call: model requests tool
        tool_call_msg = Message.assistant(
            tool_calls=[
                ToolCall(id="call_1", name="get_weather", arguments={"city": "Tokyo"})
            ]
        )
        # Second call: model responds with text
        final_msg = Message.assistant("The weather in Tokyo is 22 degrees celsius.")

        provider.chat.side_effect = [tool_call_msg, final_msg]

        agent = Agent(provider, tools=[get_weather])
        result = agent.run("What's the weather in Tokyo?")

        assert result == "The weather in Tokyo is 22 degrees celsius."
        assert provider.chat.call_count == 2
        # History: user, assistant(tool_call), tool_result, assistant(text)
        assert len(agent.history) == 4

    def test_tool_result_in_history(self) -> None:
        provider = MagicMock()
        tool_call_msg = Message.assistant(
            tool_calls=[
                ToolCall(id="call_1", name="get_weather", arguments={"city": "Paris"})
            ]
        )
        final_msg = Message.assistant("It's nice in Paris.")
        provider.chat.side_effect = [tool_call_msg, final_msg]

        agent = Agent(provider, tools=[get_weather])
        agent.run("Weather in Paris?")

        tool_result = agent.history[2]
        assert tool_result.tool_call_id == "call_1"
        assert tool_result.tool_name == "get_weather"
        assert "22 degrees celsius in Paris" in tool_result.content

    def test_multi_step_tool_calls(self) -> None:
        provider = MagicMock()
        # Step 1: get weather
        step1 = Message.assistant(
            tool_calls=[
                ToolCall(id="c1", name="get_weather", arguments={"city": "NYC"})
            ]
        )
        # Step 2: add numbers
        step2 = Message.assistant(
            tool_calls=[
                ToolCall(id="c2", name="add_numbers", arguments={"a": 22, "b": 10})
            ]
        )
        # Step 3: final text
        step3 = Message.assistant("The weather is 22 and 22+10=32.")

        provider.chat.side_effect = [step1, step2, step3]

        agent = Agent(provider, tools=[get_weather, add_numbers])
        result = agent.run("Weather and math")

        assert provider.chat.call_count == 3
        assert result == "The weather is 22 and 22+10=32."

    def test_tool_execution_error_handled(self) -> None:
        provider = MagicMock()
        tool_call_msg = Message.assistant(
            tool_calls=[
                ToolCall(id="c1", name="failing_tool", arguments={"x": "test"})
            ]
        )
        final_msg = Message.assistant("The tool failed, sorry.")
        provider.chat.side_effect = [tool_call_msg, final_msg]

        agent = Agent(provider, tools=[failing_tool])
        result = agent.run("Do something")

        assert result == "The tool failed, sorry."
        # Check that the error was sent back as tool result
        tool_result = agent.history[2]
        assert "ValueError" in tool_result.content
        assert "Something went wrong" in tool_result.content

    def test_unknown_tool_handled(self) -> None:
        provider = MagicMock()
        tool_call_msg = Message.assistant(
            tool_calls=[
                ToolCall(
                    id="c1", name="nonexistent_tool", arguments={"x": "test"}
                )
            ]
        )
        final_msg = Message.assistant("I don't have that tool.")
        provider.chat.side_effect = [tool_call_msg, final_msg]

        agent = Agent(provider)
        result = agent.run("Use a tool")

        assert result == "I don't have that tool."
        tool_result = agent.history[2]
        assert "Unknown tool" in tool_result.content

    def test_max_iterations_exceeded(self) -> None:
        provider = MagicMock()
        # Always return tool calls, never text
        provider.chat.return_value = Message.assistant(
            tool_calls=[
                ToolCall(id="c1", name="get_weather", arguments={"city": "X"})
            ]
        )

        agent = Agent(provider, tools=[get_weather], max_iterations=3)

        with pytest.raises(MaxIterationsError):
            agent.run("Loop forever")

    def test_reset_clears_history(self) -> None:
        provider = MagicMock()
        provider.chat.return_value = Message.assistant("Hello!")

        agent = Agent(provider, system_prompt="Be helpful.")
        agent.run("Hi")
        assert len(agent.history) > 1

        agent.reset()
        assert len(agent.history) == 1
        assert agent.history[0].content == "Be helpful."

    def test_reset_without_system_prompt(self) -> None:
        provider = MagicMock()
        provider.chat.return_value = Message.assistant("Hello!")

        agent = Agent(provider)
        agent.run("Hi")
        agent.reset()
        assert len(agent.history) == 0

    def test_tool_returning_dict(self) -> None:
        @tool
        def get_info(name: str) -> dict[str, str]:
            """Get info."""
            return {"name": name, "status": "ok"}

        provider = MagicMock()
        tool_call_msg = Message.assistant(
            tool_calls=[
                ToolCall(id="c1", name="get_info", arguments={"name": "test"})
            ]
        )
        final_msg = Message.assistant("Got the info.")
        provider.chat.side_effect = [tool_call_msg, final_msg]

        agent = Agent(provider, tools=[get_info])
        agent.run("Get info")

        tool_result = agent.history[2]
        assert '"name": "test"' in tool_result.content
        assert '"status": "ok"' in tool_result.content
