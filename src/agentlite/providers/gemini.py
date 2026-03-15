"""Google Gemini provider implementation."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

from agentlite.costs import estimate_cost
from agentlite.errors import ProviderError
from agentlite.types import Message, Role, ToolCall, ToolSpec, Usage


class GeminiProvider:
    """Provider for Google Gemini models with function calling.

    Requires the ``google-genai`` package and a Gemini API key
    (set via ``api_key`` param or ``GEMINI_API_KEY`` env var).
    """

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ) -> None:
        try:
            from google import genai  # type: ignore[import-untyped]
        except ImportError as e:
            raise ImportError(
                "google-genai package is required for GeminiProvider. "
                "Install it with: pip install google-genai"
            ) from e

        self.model = model
        self.last_usage: Usage | None = None
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not resolved_key:
            raise ProviderError(
                "Gemini API key required. Set GEMINI_API_KEY env var or pass api_key."
            )
        self._client = genai.Client(api_key=resolved_key)

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        from google.genai import types  # type: ignore[import-untyped]

        contents = self._build_contents(messages)
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens

        tool_declarations = None
        if tools:
            tool_declarations = [types.Tool(function_declarations=[
                self._format_tool(t) for t in tools
            ])]

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    **config_kwargs,
                    tools=tool_declarations,
                ),
            )
        except Exception as e:
            raise ProviderError(f"Gemini API error: {e}") from e

        self._extract_usage(response)
        return self._parse_response(response)

    async def achat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        from google.genai import types  # type: ignore[import-untyped]

        contents = self._build_contents(messages)
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens

        tool_declarations = None
        if tools:
            tool_declarations = [types.Tool(function_declarations=[
                self._format_tool(t) for t in tools
            ])]

        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    **config_kwargs,
                    tools=tool_declarations,
                ),
            )
        except Exception as e:
            raise ProviderError(f"Gemini API error: {e}") from e

        self._extract_usage(response)
        return self._parse_response(response)

    def stream_chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream text chunks synchronously."""
        from google.genai import types  # type: ignore[import-untyped]

        contents = self._build_contents(messages)
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens

        try:
            stream = self._client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise ProviderError(f"Gemini streaming error: {e}") from e

    def _extract_usage(self, response: Any) -> None:
        """Extract token usage from API response."""
        meta = getattr(response, "usage_metadata", None)
        if meta:
            pt = getattr(meta, "prompt_token_count", 0) or 0
            ct = getattr(meta, "candidates_token_count", 0) or 0
            self.last_usage = Usage(
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=pt + ct,
                estimated_cost=estimate_cost(self.model, pt, ct),
            )

    def _build_contents(self, messages: list[Message]) -> list[Any]:
        """Convert unified Messages to Gemini contents format."""
        from google.genai import types  # type: ignore[import-untyped]

        contents: list[Any] = []
        system_parts: list[str] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_parts.append(msg.content)
                continue

            if msg.role == Role.USER:
                contents.append(types.Content(
                    role="user",
                    parts=[types.Part(text=msg.content)],
                ))

            elif msg.role == Role.ASSISTANT:
                parts: list[Any] = []
                if msg.content:
                    parts.append(types.Part(text=msg.content))
                for tc in msg.tool_calls:
                    parts.append(types.Part(function_call=types.FunctionCall(
                        name=tc.name,
                        args=tc.arguments,
                    )))
                contents.append(types.Content(role="model", parts=parts))

            elif msg.role == Role.TOOL:
                contents.append(types.Content(
                    role="user",
                    parts=[types.Part(function_response=types.FunctionResponse(
                        name=msg.tool_name,
                        response={"result": msg.content},
                    ))],
                ))

        if system_parts:
            system_content = types.Content(
                role="user",
                parts=[types.Part(text="[System Instructions] " + " ".join(system_parts))],
            )
            contents.insert(0, system_content)
            contents.insert(1, types.Content(
                role="model",
                parts=[types.Part(text="Understood. I will follow these instructions.")],
            ))

        return contents

    @staticmethod
    def _format_tool(spec: ToolSpec) -> dict[str, Any]:
        """Convert ToolSpec to Gemini function declaration format."""
        return {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        }

    @staticmethod
    def _parse_response(response: Any) -> Message:
        """Parse Gemini response into unified Message."""
        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []

        if response.candidates and response.candidates[0].content:
            for part in response.candidates[0].content.parts:
                if part.text:
                    text_parts.append(part.text)
                elif part.function_call:
                    fc = part.function_call
                    tool_calls.append(ToolCall(
                        id=f"gemini_{uuid.uuid4().hex[:12]}",
                        name=fc.name,
                        arguments=dict(fc.args) if fc.args else {},
                    ))

        return Message.assistant(
            content="".join(text_parts),
            tool_calls=tool_calls if tool_calls else None,
        )
