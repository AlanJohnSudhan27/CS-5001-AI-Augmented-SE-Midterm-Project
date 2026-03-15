"""Tests for Groq provider message formatting."""

from __future__ import annotations

import json

from agentlite.providers.groq import GroqProvider
from agentlite.types import Message, Role, ToolCall, ToolSpec


class TestFormatMessage:
    def test_system_message(self) -> None:
        msg = Message.system("Be helpful.")
        result = GroqProvider._format_message(msg)
        assert result == {"role": "system", "content": "Be helpful."}

    def test_user_message(self) -> None:
        msg = Message.user("Hello")
        result = GroqProvider._format_message(msg)
        assert result == {"role": "user", "content": "Hello"}

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall(id="call_1", name="get_weather", arguments={"city": "Tokyo"})
        msg = Message.assistant(tool_calls=[tc])
        result = GroqProvider._format_message(msg)

        assert result["role"] == "assistant"
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["id"] == "call_1"
        assert result["tool_calls"][0]["type"] == "function"
        args = json.loads(result["tool_calls"][0]["function"]["arguments"])
        assert args == {"city": "Tokyo"}

    def test_tool_result_message(self) -> None:
        msg = Message.tool_result(
            tool_call_id="call_1", tool_name="get_weather", content="22 degrees"
        )
        result = GroqProvider._format_message(msg)
        assert result["role"] == "tool"
        assert result["tool_call_id"] == "call_1"
        assert result["name"] == "get_weather"


class TestFormatTool:
    def test_format_tool_spec(self) -> None:
        spec = ToolSpec(
            name="get_weather",
            description="Get weather.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        )
        result = GroqProvider._format_tool(spec)
        assert result["type"] == "function"
        assert result["function"]["name"] == "get_weather"


class TestParseResponse:
    def test_text_response(self) -> None:
        mock_msg = type(
            "MockMessage", (), {"content": "Hello!", "tool_calls": None}
        )()
        result = GroqProvider._parse_response(mock_msg)
        assert result.role == Role.ASSISTANT
        assert result.content == "Hello!"
        assert result.tool_calls == []

    def test_tool_call_response(self) -> None:
        mock_fn = type(
            "MockFunction",
            (),
            {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
        )()
        mock_tc = type(
            "MockToolCall", (), {"id": "call_abc", "function": mock_fn}
        )()
        mock_msg = type(
            "MockMessage", (), {"content": None, "tool_calls": [mock_tc]}
        )()
        result = GroqProvider._parse_response(mock_msg)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].id == "call_abc"
        assert result.tool_calls[0].name == "get_weather"
        assert result.tool_calls[0].arguments == {"city": "Tokyo"}

    def test_malformed_json_arguments(self) -> None:
        mock_fn = type(
            "MockFunction", (), {"name": "fn", "arguments": "bad json"}
        )()
        mock_tc = type("MockToolCall", (), {"id": "c1", "function": mock_fn})()
        mock_msg = type(
            "MockMessage", (), {"content": None, "tool_calls": [mock_tc]}
        )()
        result = GroqProvider._parse_response(mock_msg)
        assert result.tool_calls[0].arguments == {"_raw": "bad json"}
