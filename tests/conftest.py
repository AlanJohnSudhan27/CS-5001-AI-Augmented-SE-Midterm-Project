"""Shared test fixtures."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from agentlite.types import Message, ToolSpec


@pytest.fixture
def mock_provider() -> MagicMock:
    """Create a mock provider for agent tests."""
    return MagicMock()


@pytest.fixture
def sample_tool_spec() -> ToolSpec:
    return ToolSpec(
        name="get_weather",
        description="Get current weather for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string"},
            },
            "required": ["city"],
        },
    )
