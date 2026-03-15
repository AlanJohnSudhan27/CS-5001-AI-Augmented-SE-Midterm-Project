"""Core Agent class with the tool-calling loop."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any, Callable

from agentlite.errors import MaxIterationsError
from agentlite.provider import Provider
from agentlite.tools import generate_tool_spec, get_tool_spec, is_tool
from agentlite.types import Message, ToolCall, ToolSpec, Usage

logger = logging.getLogger(__name__)

_ZERO_USAGE = Usage()


class Agent:
    """Core agent that runs the tool-calling loop.

    Usage:
        agent = Agent(
            provider=OpenAIProvider(model="gpt-4o"),
            system_prompt="You are a helpful assistant.",
            tools=[get_weather],
        )
        response = agent.run("What's the weather in Tokyo?")
    """

    def __init__(
        self,
        provider: Provider,
        *,
        system_prompt: str = "",
        tools: list[Callable[..., Any]] | None = None,
        max_iterations: int = 10,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> None:
        self.provider = provider
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.max_tokens = max_tokens

        self._tools: dict[str, Callable[..., Any]] = {}
        self._tool_specs: list[ToolSpec] = []
        self._history: list[Message] = []
        self._last_usage: Usage | None = None
        self._total_usage: Usage = _ZERO_USAGE

        if system_prompt:
            self._history.append(Message.system(system_prompt))

        for func in tools or []:
            self.register_tool(func)

    def register_tool(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        """Register a callable as a tool. Works with @tool-decorated or plain functions."""
        if is_tool(func):
            spec = get_tool_spec(func)
        else:
            spec = generate_tool_spec(
                func, name_override=name, desc_override=description
            )

        self._tools[spec.name] = func
        self._tool_specs.append(spec)

    def _accumulate_usage(self) -> None:
        """Pull last_usage from provider and accumulate into totals."""
        usage = getattr(self.provider, "last_usage", None)
        if isinstance(usage, Usage):
            self._last_usage = usage
            self._total_usage = self._total_usage + usage

    @property
    def last_usage(self) -> Usage | None:
        """Token usage from the most recent provider call."""
        return self._last_usage

    @property
    def total_usage(self) -> Usage:
        """Cumulative token usage across all provider calls."""
        return self._total_usage

    def run(self, user_message: str) -> str:
        """Send a user message and run the full agent loop. Returns final text."""
        self._history.append(Message.user(user_message))

        for _ in range(self.max_iterations):
            response = self.provider.chat(
                messages=self._history,
                tools=self._tool_specs if self._tool_specs else None,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            self._accumulate_usage()
            self._history.append(response)

            if not response.tool_calls:
                return response.content

            for tc in response.tool_calls:
                result_content = self._execute_tool(tc)
                self._history.append(
                    Message.tool_result(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=result_content,
                    )
                )

        raise MaxIterationsError(
            f"Agent loop exceeded {self.max_iterations} iterations"
        )

    async def arun(self, user_message: str) -> str:
        """Async variant of run."""
        self._history.append(Message.user(user_message))

        for _ in range(self.max_iterations):
            response = await self.provider.achat(
                messages=self._history,
                tools=self._tool_specs if self._tool_specs else None,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            self._accumulate_usage()
            self._history.append(response)

            if not response.tool_calls:
                return response.content

            for tc in response.tool_calls:
                result_content = self._execute_tool(tc)
                self._history.append(
                    Message.tool_result(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=result_content,
                    )
                )

        raise MaxIterationsError(
            f"Agent loop exceeded {self.max_iterations} iterations"
        )

    def run_stream(self, user_message: str) -> Iterator[str]:
        """Run the agent loop, streaming the final text response.

        Tool-calling iterations use normal ``chat()`` (need full structure).
        The final text response is streamed if the provider supports it.
        """
        self._history.append(Message.user(user_message))

        for _ in range(self.max_iterations):
            response = self.provider.chat(
                messages=self._history,
                tools=self._tool_specs if self._tool_specs else None,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            self._accumulate_usage()
            self._history.append(response)

            if not response.tool_calls:
                # No tools invoked — this was a text reply.
                # Re-do as streaming if provider supports it.
                stream_fn = getattr(self.provider, "stream_chat", None)
                if stream_fn is not None:
                    # Remove the non-streamed response we just appended
                    self._history.pop()
                    collected: list[str] = []
                    for chunk in stream_fn(
                        messages=self._history,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    ):
                        collected.append(chunk)
                        yield chunk
                    # Record the full text in history
                    full_text = "".join(collected)
                    self._history.append(Message.assistant(content=full_text))
                else:
                    # Fallback: yield the whole content as one chunk
                    yield response.content
                return

            for tc in response.tool_calls:
                result_content = self._execute_tool(tc)
                self._history.append(
                    Message.tool_result(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=result_content,
                    )
                )

        raise MaxIterationsError(
            f"Agent loop exceeded {self.max_iterations} iterations"
        )

    def _execute_tool(self, tool_call: ToolCall) -> str:
        """Execute a tool and return its result as a string."""
        func = self._tools.get(tool_call.name)
        if func is None:
            error_msg = f"Unknown tool: '{tool_call.name}'"
            logger.warning(error_msg)
            return json.dumps({"error": error_msg})

        try:
            result = func(**tool_call.arguments)
            if isinstance(result, str):
                return result
            return json.dumps(result, default=str)
        except Exception as e:
            logger.exception(f"Tool '{tool_call.name}' raised an error")
            return json.dumps({"error": f"{type(e).__name__}: {e}"})

    @property
    def history(self) -> list[Message]:
        """Read-only access to conversation history."""
        return list(self._history)

    def reset(self) -> None:
        """Clear conversation history and usage counters (retains system prompt and tools)."""
        self._history = []
        self._last_usage = None
        self._total_usage = _ZERO_USAGE
        if self.system_prompt:
            self._history.append(Message.system(self.system_prompt))
