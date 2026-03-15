"""Tests for OpenAI provider message formatting."""

from __future__ import annotations

import json

from agentlite.providers.openai import OpenAIProvider
from agentlite.types import Message, Role, ToolCall, ToolSpec


class TestFormatMessage:
    def test_system_message(self) -> None:
        msg = Message.system("Be helpful.")
        result = OpenAIProvider._format_message(msg)
        assert result == {"role": "system", "content": "Be helpful."}

    def test_user_message(self) -> None:
        msg = Message.user("Hello")
        result = OpenAIProvider._format_message(msg)
        assert result == {"role": "user", "content": "Hello"}

    def test_assistant_text_message(self) -> None:
        msg = Message.assistant("Hi there!")
        result = OpenAIProvider._format_message(msg)
        assert result == {"role": "assistant", "content": "Hi there!"}

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall(id="call_1", name="get_weather", arguments={"city": "Tokyo"})
        msg = Message.assistant(tool_calls=[tc])
        result = OpenAIProvider._format_message(msg)

        assert result["role"] == "assistant"
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["id"] == "call_1"
        assert result["tool_calls"][0]["type"] == "function"
        assert result["tool_calls"][0]["function"]["name"] == "get_weather"
        # Arguments should be JSON string
        args = json.loads(result["tool_calls"][0]["function"]["arguments"])
        assert args == {"city": "Tokyo"}

    def test_tool_result_message(self) -> None:
        msg = Message.tool_result(
            tool_call_id="call_1", tool_name="get_weather", content="22 degrees"
        )
        result = OpenAIProvider._format_message(msg)

        assert result["role"] == "tool"
        assert result["content"] == "22 degrees"
        assert result["tool_call_id"] == "call_1"
        assert result["name"] == "get_weather"


class TestFormatTool:
    def test_format_tool_spec(self) -> None:
        spec = ToolSpec(
            name="get_weather",
            description="Get weather for a city.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        )
        result = OpenAIProvider._format_tool(spec)

        assert result["type"] == "function"
        assert result["function"]["name"] == "get_weather"
        assert result["function"]["description"] == "Get weather for a city."
        assert result["function"]["parameters"]["properties"]["city"] == {
            "type": "string"
        }


class TestParseResponse:
    def test_text_response(self) -> None:
        mock_msg = type(
            "MockMessage",
            (),
            {"content": "Hello!", "tool_calls": None},
        )()
        result = OpenAIProvider._parse_response(mock_msg)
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
            "MockToolCall",
            (),
            {"id": "call_abc", "function": mock_fn},
        )()
        mock_msg = type(
            "MockMessage",
            (),
            {"content": None, "tool_calls": [mock_tc]},
        )()

        result = OpenAIProvider._parse_response(mock_msg)
        assert result.role == Role.ASSISTANT
        assert result.content == ""
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].id == "call_abc"
        assert result.tool_calls[0].name == "get_weather"
        assert result.tool_calls[0].arguments == {"city": "Tokyo"}

    def test_malformed_json_arguments(self) -> None:
        mock_fn = type(
            "MockFunction",
            (),
            {"name": "fn", "arguments": "not valid json"},
        )()
        mock_tc = type(
            "MockToolCall",
            (),
            {"id": "call_1", "function": mock_fn},
        )()
        mock_msg = type(
            "MockMessage",
            (),
            {"content": None, "tool_calls": [mock_tc]},
        )()

        result = OpenAIProvider._parse_response(mock_msg)
        assert result.tool_calls[0].arguments == {"_raw": "not valid json"}
