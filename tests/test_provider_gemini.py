"""Tests for Gemini provider message formatting."""

from __future__ import annotations

from agentlite.providers.gemini import GeminiProvider
from agentlite.types import Message, Role, ToolCall, ToolSpec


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
        result = GeminiProvider._format_tool(spec)
        assert result["name"] == "get_weather"
        assert result["description"] == "Get weather for a city."
        assert result["parameters"]["properties"]["city"] == {"type": "string"}


class TestParseResponse:
    def test_text_response(self) -> None:
        mock_part = type("MockPart", (), {"text": "Hello!", "function_call": None})()
        mock_content = type("MockContent", (), {"parts": [mock_part]})()
        mock_candidate = type("MockCandidate", (), {"content": mock_content})()
        mock_response = type("MockResponse", (), {"candidates": [mock_candidate]})()

        result = GeminiProvider._parse_response(mock_response)
        assert result.role == Role.ASSISTANT
        assert result.content == "Hello!"
        assert result.tool_calls == []

    def test_function_call_response(self) -> None:
        mock_fc = type(
            "MockFunctionCall", (), {"name": "get_weather", "args": {"city": "Tokyo"}}
        )()
        mock_part = type("MockPart", (), {"text": None, "function_call": mock_fc})()
        mock_content = type("MockContent", (), {"parts": [mock_part]})()
        mock_candidate = type("MockCandidate", (), {"content": mock_content})()
        mock_response = type("MockResponse", (), {"candidates": [mock_candidate]})()

        result = GeminiProvider._parse_response(mock_response)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "get_weather"
        assert result.tool_calls[0].arguments == {"city": "Tokyo"}
        assert result.tool_calls[0].id.startswith("gemini_")

    def test_mixed_text_and_function_call(self) -> None:
        mock_fc = type("MockFunctionCall", (), {"name": "fn", "args": {"x": 1}})()
        mock_part_text = type("MockPart", (), {"text": "Let me check.", "function_call": None})()
        mock_part_fc = type("MockPart", (), {"text": None, "function_call": mock_fc})()
        mock_content = type("MockContent", (), {"parts": [mock_part_text, mock_part_fc]})()
        mock_candidate = type("MockCandidate", (), {"content": mock_content})()
        mock_response = type("MockResponse", (), {"candidates": [mock_candidate]})()

        result = GeminiProvider._parse_response(mock_response)
        assert result.content == "Let me check."
        assert len(result.tool_calls) == 1

    def test_empty_candidates(self) -> None:
        mock_response = type("MockResponse", (), {"candidates": []})()
        result = GeminiProvider._parse_response(mock_response)
        assert result.content == ""
        assert result.tool_calls == []
