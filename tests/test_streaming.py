"""Tests for Agent.run_stream()."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentlite.agent import Agent
from agentlite.types import Message, ToolCall, ToolSpec


class TestRunStream:
    def test_stream_no_tools(self):
        """When provider has stream_chat, chunks are yielded."""
        provider = MagicMock()
        # First chat() call returns a text response (no tool calls)
        provider.chat.return_value = Message.assistant(content="Hello world")
        provider.stream_chat.return_value = iter(["Hello ", "world"])
        provider.last_usage = None

        agent = Agent(provider=provider)
        chunks = list(agent.run_stream("Hi"))

        assert chunks == ["Hello ", "world"]
        provider.stream_chat.assert_called_once()

    def test_stream_fallback_no_stream_chat(self):
        """When provider lacks stream_chat, full content is yielded as one chunk."""
        provider = MagicMock(spec=["chat", "achat"])
        provider.chat.return_value = Message.assistant(content="Full reply")

        agent = Agent(provider=provider)
        chunks = list(agent.run_stream("Hi"))

        assert chunks == ["Full reply"]

    def test_stream_with_tool_calls(self):
        """Tool calls are executed normally, then final response is streamed."""
        provider = MagicMock()
        provider.last_usage = None

        # First call: tool call
        tool_response = Message.assistant(
            content="",
            tool_calls=[ToolCall(id="t1", name="greet", arguments={"name": "Alice"})],
        )
        # Second call: text response
        text_response = Message.assistant(content="Done!")

        provider.chat.side_effect = [tool_response, text_response]
        provider.stream_chat.return_value = iter(["Done", "!"])

        def greet(name: str) -> str:
            return f"Hi {name}"

        agent = Agent(provider=provider, tools=[greet])
        chunks = list(agent.run_stream("Say hi to Alice"))

        assert "".join(chunks) == "Done!"
        # chat called twice (tool iteration + text), stream_chat once (final)
        assert provider.chat.call_count == 2
        provider.stream_chat.assert_called_once()

    def test_stream_records_history(self):
        """Streamed text should be recorded in agent history."""
        provider = MagicMock()
        provider.chat.return_value = Message.assistant(content="placeholder")
        provider.stream_chat.return_value = iter(["A", "B", "C"])
        provider.last_usage = None

        agent = Agent(provider=provider)
        list(agent.run_stream("Test"))

        # Last message in history should be the assembled streamed text
        assert agent.history[-1].content == "ABC"

    def test_stream_max_iterations(self):
        """Should raise MaxIterationsError if loop doesn't terminate."""
        provider = MagicMock()
        provider.last_usage = None
        # Always return tool calls
        provider.chat.return_value = Message.assistant(
            content="",
            tool_calls=[ToolCall(id="t1", name="noop", arguments={})],
        )

        def noop() -> str:
            return "ok"

        agent = Agent(provider=provider, tools=[noop], max_iterations=2)

        with pytest.raises(Exception, match="exceeded"):
            list(agent.run_stream("Go"))
