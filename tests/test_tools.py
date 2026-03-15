"""Tests for agentlite.tools — schema generation and @tool decorator."""

from __future__ import annotations

from typing import Literal, Optional

import pytest

from agentlite.errors import SchemaGenerationError
from agentlite.tools import generate_tool_spec, get_tool_spec, is_tool, tool


class TestSchemaGeneration:
    def test_string_param(self) -> None:
        def fn(name: str) -> str:
            """Greet someone."""
            return f"Hello {name}"

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["name"] == {"type": "string"}
        assert spec.parameters["required"] == ["name"]

    def test_int_param(self) -> None:
        def fn(count: int) -> str:
            """Count items."""
            return str(count)

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["count"] == {"type": "integer"}

    def test_float_param(self) -> None:
        def fn(value: float) -> str:
            """Process value."""
            return str(value)

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["value"] == {"type": "number"}

    def test_bool_param(self) -> None:
        def fn(flag: bool) -> str:
            """Check flag."""
            return str(flag)

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["flag"] == {"type": "boolean"}

    def test_list_param(self) -> None:
        def fn(items: list[str]) -> str:
            """Process items."""
            return str(items)

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["items"] == {
            "type": "array",
            "items": {"type": "string"},
        }

    def test_dict_param(self) -> None:
        def fn(data: dict[str, int]) -> str:
            """Process data."""
            return str(data)

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["data"] == {
            "type": "object",
            "additionalProperties": {"type": "integer"},
        }

    def test_optional_param(self) -> None:
        def fn(name: Optional[str] = None) -> str:
            """Optional greeting."""
            return f"Hello {name}"

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["name"] == {
            "type": "string",
            "nullable": True,
        }
        assert "required" not in spec.parameters

    def test_literal_param(self) -> None:
        def fn(unit: Literal["celsius", "fahrenheit"]) -> str:
            """Get unit."""
            return unit

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["unit"] == {
            "type": "string",
            "enum": ["celsius", "fahrenheit"],
        }

    def test_required_and_optional(self) -> None:
        def fn(city: str, unit: str = "celsius") -> str:
            """Get weather."""
            return f"{city} {unit}"

        spec = generate_tool_spec(fn)
        assert spec.parameters["required"] == ["city"]
        assert "city" in spec.parameters["properties"]
        assert "unit" in spec.parameters["properties"]

    def test_missing_type_hint_raises(self) -> None:
        def fn(name) -> str:  # type: ignore[no-untyped-def]
            """No hints."""
            return str(name)

        with pytest.raises(SchemaGenerationError, match="no type annotation"):
            generate_tool_spec(fn)

    def test_unsupported_type_raises(self) -> None:
        def fn(x: set[str]) -> str:
            """Set param."""
            return str(x)

        with pytest.raises(SchemaGenerationError, match="Cannot convert type"):
            generate_tool_spec(fn)

    def test_description_from_docstring(self) -> None:
        def fn(city: str) -> str:
            """Get the current weather for a city."""
            return city

        spec = generate_tool_spec(fn)
        assert spec.description == "Get the current weather for a city."

    def test_name_from_function(self) -> None:
        def my_tool(x: str) -> str:
            """Do something."""
            return x

        spec = generate_tool_spec(my_tool)
        assert spec.name == "my_tool"

    def test_name_override(self) -> None:
        def fn(x: str) -> str:
            """Do something."""
            return x

        spec = generate_tool_spec(fn, name_override="custom_name")
        assert spec.name == "custom_name"

    def test_description_override(self) -> None:
        def fn(x: str) -> str:
            """Original doc."""
            return x

        spec = generate_tool_spec(fn, desc_override="Custom description")
        assert spec.description == "Custom description"


class TestDocstringParsing:
    def test_google_style_args(self) -> None:
        def fn(city: str, unit: str = "celsius") -> str:
            """Get weather.

            Args:
                city: The city name.
                unit: Temperature unit.
            """
            return f"{city} {unit}"

        spec = generate_tool_spec(fn)
        assert spec.parameters["properties"]["city"]["description"] == "The city name."
        assert (
            spec.parameters["properties"]["unit"]["description"]
            == "Temperature unit."
        )


class TestToolDecorator:
    def test_basic_decorator(self) -> None:
        @tool
        def get_weather(city: str) -> str:
            """Get weather."""
            return city

        assert is_tool(get_weather)
        spec = get_tool_spec(get_weather)
        assert spec.name == "get_weather"
        assert spec.description == "Get weather."

    def test_decorator_with_args(self) -> None:
        @tool(name="weather", description="Custom desc")
        def get_weather(city: str) -> str:
            """Original doc."""
            return city

        spec = get_tool_spec(get_weather)
        assert spec.name == "weather"
        assert spec.description == "Custom desc"

    def test_decorated_function_still_callable(self) -> None:
        @tool
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        assert add(2, 3) == 5

    def test_is_tool_on_plain_function(self) -> None:
        def fn(x: str) -> str:
            return x

        assert not is_tool(fn)
