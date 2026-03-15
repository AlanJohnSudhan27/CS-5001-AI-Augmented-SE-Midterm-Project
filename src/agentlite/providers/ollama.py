"""Ollama provider implementation."""

from __future__ import annotations

import json as _json
import uuid
from collections.abc import Iterator
from typing import Any

import httpx

from agentlite.costs import estimate_cost
from agentlite.errors import ProviderError
from agentlite.types import Message, Role, ToolCall, ToolSpec, Usage


class OllamaProvider:
    """Provider for local Ollama models with tool calling."""

    def __init__(
        self,
        *,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.last_usage: Usage | None = None
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)
        self._async_client = httpx.AsyncClient(timeout=timeout)

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        payload = self._build_payload(messages, tools, temperature, max_tokens)

        try:
            resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"Ollama error: {e}") from e

        data = resp.json()
        self._extract_usage(data)
        return self._parse_response(data["message"])

    async def achat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Message:
        payload = self._build_payload(messages, tools, temperature, max_tokens)

        try:
            resp = await self._async_client.post(
                f"{self.base_url}/api/chat", json=payload
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"Ollama error: {e}") from e

        data = resp.json()
        self._extract_usage(data)
        return self._parse_response(data["message"])

    def stream_chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream text chunks synchronously."""
        payload = self._build_payload(messages, tools, temperature, max_tokens)
        payload["stream"] = True

        try:
            with self._client.stream(
                "POST", f"{self.base_url}/api/chat", json=payload
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        data = _json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
        except httpx.HTTPError as e:
            raise ProviderError(f"Ollama streaming error: {e}") from e

    def _extract_usage(self, data: dict[str, Any]) -> None:
        """Extract token usage from Ollama response."""
        pt = data.get("prompt_eval_count", 0) or 0
        ct = data.get("eval_count", 0) or 0
        if pt or ct:
            self.last_usage = Usage(
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=pt + ct,
                estimated_cost=estimate_cost(self.model, pt, ct),
            )

    def _build_payload(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        temperature: float,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._format_message(m) for m in messages],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if tools:
            payload["tools"] = [self._format_tool(t) for t in tools]
        return payload

    @staticmethod
    def _format_message(msg: Message) -> dict[str, Any]:
        """Convert unified Message to Ollama API format."""
        d: dict[str, Any] = {"role": msg.role.value, "content": msg.content}
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            d["tool_calls"] = [
                {"function": {"name": tc.name, "arguments": tc.arguments}}
                for tc in msg.tool_calls
            ]
        return d

    @staticmethod
    def _format_tool(spec: ToolSpec) -> dict[str, Any]:
        """Convert ToolSpec to Ollama tools format."""
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }

    @staticmethod
    def _parse_response(msg_data: dict[str, Any]) -> Message:
        """Parse Ollama response into unified Message."""
        tool_calls: list[ToolCall] = []
        if msg_data.get("tool_calls"):
            for tc in msg_data["tool_calls"]:
                fn = tc["function"]
                tool_calls.append(
                    ToolCall(
                        id=f"ollama_{uuid.uuid4().hex[:12]}",
                        name=fn["name"],
                        arguments=fn["arguments"],
                    )
                )
        return Message.assistant(
            content=msg_data.get("content", ""),
            tool_calls=tool_calls if tool_calls else None,
        )
