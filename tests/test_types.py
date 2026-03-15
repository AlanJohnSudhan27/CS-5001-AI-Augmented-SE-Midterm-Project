"""Tests for agentlite.types."""

from dataclasses import FrozenInstanceError

import pytest

from agentlite.types import Message, Role, ToolCall, ToolSpec


class TestRole:
    def test_role_values(self) -> None:
        assert Role.SYSTEM.value == "system"
        assert Role.USER.value == "user"
        assert Role.ASSISTANT.value == "assistant"
        assert Role.TOOL.value == "tool"

    def test_role_is_string(self) -> None:
        assert isinstance(Role.SYSTEM, str)
        assert Role.USER == "user"


class TestToolCall:
    def test_create(self) -> None:
        tc = ToolCall(id="call_1", name="get_weather", arguments={"city": "Tokyo"})
        assert tc.id == "call_1"
        assert tc.name == "get_weather"
        assert tc.arguments == {"city": "Tokyo"}

    def test_frozen(self) -> None:
        tc = ToolCall(id="call_1", name="test", arguments={})
        with pytest.raises(FrozenInstanceError):
            tc.name = "other"  # type: ignore[misc]


class TestMessage:
    def test_system_factory(self) -> None:
        msg = Message.system("You are helpful.")
        assert msg.role == Role.SYSTEM
        assert msg.content == "You are helpful."
        assert msg.tool_calls == []

    def test_user_factory(self) -> None:
        msg = Message.user("Hello")
        assert msg.role == Role.USER
        assert msg.content == "Hello"

    def test_assistant_factory_text(self) -> None:
        msg = Message.assistant("Hi there!")
        assert msg.role == Role.ASSISTANT
        assert msg.content == "Hi there!"
        assert msg.tool_calls == []

    def test_assistant_factory_with_tool_calls(self) -> None:
        tc = ToolCall(id="c1", name="fn", arguments={"x": 1})
        msg = Message.assistant(tool_calls=[tc])
        assert msg.tool_calls == [tc]
        assert msg.content == ""

    def test_tool_result_factory(self) -> None:
        msg = Message.tool_result(
            tool_call_id="c1", tool_name="fn", content="result"
        )
        assert msg.role == Role.TOOL
        assert msg.tool_call_id == "c1"
        assert msg.tool_name == "fn"
        assert msg.content == "result"

    def test_frozen(self) -> None:
        msg = Message.user("test")
        with pytest.raises(FrozenInstanceError):
            msg.content = "other"  # type: ignore[misc]


class TestToolSpec:
    def test_create(self) -> None:
        spec = ToolSpec(
            name="test",
            description="A test tool",
            parameters={"type": "object", "properties": {}},
        )
        assert spec.name == "test"
        assert spec.description == "A test tool"
