"""Provider Protocol for LLM backends."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agentlite.types import Message, ToolSpec


@runtime_checkable
class Provider(Protocol):
    """Structural interface for LLM providers."""

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        """Send messages and return the assistant's response."""
        ...

    async def achat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        """Async variant of chat."""
        ...
