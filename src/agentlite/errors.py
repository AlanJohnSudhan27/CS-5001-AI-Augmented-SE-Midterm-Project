"""Custom exception hierarchy for agentlite."""


class AgentLiteError(Exception):
    """Base exception for agentlite."""


class ToolExecutionError(AgentLiteError):
    """Raised when a tool function fails during execution."""

    def __init__(self, tool_name: str, original_error: Exception) -> None:
        self.tool_name = tool_name
        self.original_error = original_error
        super().__init__(f"Tool '{tool_name}' failed: {original_error}")


class ProviderError(AgentLiteError):
    """Raised when an LLM provider returns an error."""


class SchemaGenerationError(AgentLiteError):
    """Raised when type hints cannot be converted to a JSON schema."""


class MaxIterationsError(AgentLiteError):
    """Raised when the agent loop exceeds the maximum iteration count."""
