"""Provider factory with auto-detection from environment variables."""

from __future__ import annotations

import importlib
import os
from typing import Any

from agentlite.provider import Provider

# Registry: name -> (module_path, class_name, default_model, env_var)
_REGISTRY: dict[str, tuple[str, str, str, str | None]] = {
    "gemini": (
        "agentlite.providers.gemini",
        "GeminiProvider",
        "gemini-2.5-flash",
        "GEMINI_API_KEY",
    ),
    "groq": (
        "agentlite.providers.groq",
        "GroqProvider",
        "llama-3.3-70b-versatile",
        "GROQ_API_KEY",
    ),
    "openai": (
        "agentlite.providers.openai",
        "OpenAIProvider",
        "gpt-4o",
        "OPENAI_API_KEY",
    ),
    "ollama": (
        "agentlite.providers.ollama",
        "OllamaProvider",
        "llama3.2:3b",
        None,  # No API key needed for local Ollama
    ),
}

# Order for auto-detection (check env vars in this order)
_AUTO_DETECT_ORDER = ["gemini", "groq", "openai"]


def create_provider(
    name: str | None = None,
    *,
    model: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> Provider:
    """Create a provider by name with optional overrides.

    If *name* is ``None``, auto-detects the first provider whose API key
    environment variable is set (checks Gemini, Groq, OpenAI in order).

    Args:
        name: Provider name (``"gemini"``, ``"groq"``, ``"openai"``, ``"ollama"``).
              ``None`` to auto-detect from environment variables.
        model: Override the default model for the provider.
        api_key: Override the API key (ignored by Ollama).
        **kwargs: Extra keyword arguments forwarded to the provider constructor.

    Returns:
        A configured provider instance.

    Raises:
        ValueError: If *name* is unknown or no provider could be auto-detected.
    """
    if name is None:
        name = _auto_detect()

    entry = _REGISTRY.get(name)
    if entry is None:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(
            f"Unknown provider '{name}'. Available providers: {available}"
        )

    module_path, class_name, default_model, _ = entry

    # Lazy import — only load the SDK you actually use
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)

    ctor_kwargs: dict[str, Any] = {"model": model or default_model, **kwargs}
    if api_key is not None and name != "ollama":
        ctor_kwargs["api_key"] = api_key

    return cls(**ctor_kwargs)  # type: ignore[return-value]


def _auto_detect() -> str:
    """Detect provider from environment variables."""
    for provider_name in _AUTO_DETECT_ORDER:
        _, _, _, env_var = _REGISTRY[provider_name]
        if env_var and os.environ.get(env_var):
            return provider_name

    raise ValueError(
        "No provider specified and none could be auto-detected. "
        "Set one of GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY, "
        "or pass name='ollama' for local models."
    )
