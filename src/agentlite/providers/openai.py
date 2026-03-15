"""OpenAI provider implementation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import openai

from agentlite.costs import estimate_cost
from agentlite.errors import ProviderError
from agentlite.types import Message, Role, ToolCall, ToolSpec, Usage


class OpenAIProvider:
    """Provider for OpenAI GPT models with function calling."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
        organization: str | None = None,
    ) -> None:
        self.model = model
        self.last_usage: Usage | None = None
        self._client = openai.OpenAI(
            api_key=api_key, base_url=base_url, organization=organization
        )
        self._async_client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, organization=organization
        )

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [self._format_message(m) for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = [self._format_tool(t) for t in tools]

        try:
            response = self._client.chat.completions.create(**kwargs)
        except openai.APIError as e:
            raise ProviderError(f"OpenAI API error: {e}") from e

        self._extract_usage(response)
        return self._parse_response(response.choices[0].message)

    async def achat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [self._format_message(m) for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = [self._format_tool(t) for t in tools]

        try:
            response = await self._async_client.chat.completions.create(**kwargs)
        except openai.APIError as e:
            raise ProviderError(f"OpenAI API error: {e}") from e

        self._extract_usage(response)
        return self._parse_response(response.choices[0].message)

    def stream_chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream text chunks synchronously."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [self._format_message(m) for m in messages],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        try:
            stream = self._client.chat.completions.create(**kwargs)
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
        except openai.APIError as e:
            raise ProviderError(f"OpenAI streaming error: {e}") from e

    def _extract_usage(self, response: Any) -> None:
        """Extract token usage from API response."""
        raw = getattr(response, "usage", None)
        if raw:
            pt = raw.prompt_tokens or 0
            ct = raw.completion_tokens or 0
            self.last_usage = Usage(
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=raw.total_tokens or 0,
                estimated_cost=estimate_cost(self.model, pt, ct),
            )

    @staticmethod
    def _format_message(msg: Message) -> dict[str, Any]:
        """Convert unified Message to OpenAI API format."""
        d: dict[str, Any] = {"role": msg.role.value, "content": msg.content}
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in msg.tool_calls
            ]
        if msg.role == Role.TOOL:
            d["tool_call_id"] = msg.tool_call_id
            d["name"] = msg.tool_name
        return d

    @staticmethod
    def _format_tool(spec: ToolSpec) -> dict[str, Any]:
        """Convert ToolSpec to OpenAI tools format."""
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }

    @staticmethod
    def _parse_response(choice_message: Any) -> Message:
        """Parse OpenAI response message into unified Message."""
        tool_calls: list[ToolCall] = []
        if choice_message.tool_calls:
            for tc in choice_message.tool_calls:
                try:
                    arguments = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    arguments = {"_raw": tc.function.arguments}
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=arguments,
                    )
                )
        return Message.assistant(
            content=choice_message.content or "",
            tool_calls=tool_calls if tool_calls else None,
        )
