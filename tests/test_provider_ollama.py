"""Tests for Ollama provider message formatting."""

from __future__ import annotations

from agentlite.providers.ollama import OllamaProvider
from agentlite.types import Message, Role, ToolCall, ToolSpec


class TestFormatMessage:
    def test_system_message(self) -> None:
        msg = Message.system("Be helpful.")
        result = OllamaProvider._format_message(msg)
        assert result == {"role": "system", "content": "Be helpful."}

    def test_user_message(self) -> None:
        msg = Message.user("Hello")
        result = OllamaProvider._format_message(msg)
        assert result == {"role": "user", "content": "Hello"}

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall(id="ollama_123", name="get_weather", arguments={"city": "Tokyo"})
        msg = Message.assistant(tool_calls=[tc])
        result = OllamaProvider._format_message(msg)

        assert result["role"] == "assistant"
        assert len(result["tool_calls"]) == 1
        # Ollama uses dict arguments, not JSON strings
        assert result["tool_calls"][0]["function"]["arguments"] == {"city": "Tokyo"}
        # No tool_call_id in Ollama format
        assert "id" not in result["tool_calls"][0]

    def test_tool_result_message(self) -> None:
        msg = Message.tool_result(
            tool_call_id="ollama_123", tool_name="get_weather", content="22 degrees"
        )
        result = OllamaProvider._format_message(msg)
        assert result["role"] == "tool"
        assert result["content"] == "22 degrees"
        # Ollama doesn't use tool_call_id
        assert "tool_call_id" not in result


class TestFormatTool:
    def test_format_matches_openai_structure(self) -> None:
        spec = ToolSpec(
            name="get_weather",
            description="Get weather.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        )
        result = OllamaProvider._format_tool(spec)
        assert result["type"] == "function"
        assert result["function"]["name"] == "get_weather"


class TestParseResponse:
    def test_text_response(self) -> None:
        data = {"role": "assistant", "content": "Hello!"}
        result = OllamaProvider._parse_response(data)
        assert result.role == Role.ASSISTANT
        assert result.content == "Hello!"
        assert result.tool_calls == []

    def test_tool_call_response(self) -> None:
        data = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Tokyo"},
                    }
                }
            ],
        }
        result = OllamaProvider._parse_response(data)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "get_weather"
        # Arguments should be a dict (not parsed from JSON string)
        assert result.tool_calls[0].arguments == {"city": "Tokyo"}
        # Synthetic ID should be generated
        assert result.tool_calls[0].id.startswith("ollama_")

    def test_empty_tool_calls(self) -> None:
        data = {"role": "assistant", "content": "Just text", "tool_calls": []}
        result = OllamaProvider._parse_response(data)
        assert result.tool_calls == []

    def test_no_content_field(self) -> None:
        data = {"role": "assistant"}
        result = OllamaProvider._parse_response(data)
        assert result.content == ""
