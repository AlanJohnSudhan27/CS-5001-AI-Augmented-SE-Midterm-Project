"""agentlite — Lightweight, type-safe LLM agent framework with tool calling."""

from agentlite.agent import Agent
from agentlite.errors import (
    AgentLiteError,
    MaxIterationsError,
    ProviderError,
    SchemaGenerationError,
    ToolExecutionError,
)
from agentlite.factory import create_provider
from agentlite.provider import Provider
from agentlite.providers.gemini import GeminiProvider
from agentlite.providers.groq import GroqProvider
from agentlite.providers.ollama import OllamaProvider
from agentlite.providers.openai import OpenAIProvider
from agentlite.tools import tool
from agentlite.types import Message, Role, ToolCall, ToolSpec, Usage

__all__ = [
    "Agent",
    "AgentLiteError",
    "GeminiProvider",
    "GroqProvider",
    "MaxIterationsError",
    "Message",
    "OllamaProvider",
    "OpenAIProvider",
    "Provider",
    "ProviderError",
    "Role",
    "SchemaGenerationError",
    "ToolCall",
    "ToolExecutionError",
    "ToolSpec",
    "Usage",
    "create_provider",
    "tool",
]
