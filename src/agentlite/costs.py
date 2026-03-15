"""Token cost rates per model (USD per token)."""

from __future__ import annotations

# Format: model_name -> (input_cost_per_token, output_cost_per_token)
MODEL_COSTS: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o": (2.50e-6, 10.0e-6),
    "gpt-4o-mini": (0.15e-6, 0.60e-6),
    "gpt-4-turbo": (10.0e-6, 30.0e-6),
    # Gemini
    "gemini-2.5-flash": (0.15e-6, 0.60e-6),
    "gemini-2.5-flash-lite": (0.075e-6, 0.30e-6),
    "gemini-1.5-pro": (1.25e-6, 5.0e-6),
    "gemini-1.5-flash": (0.075e-6, 0.30e-6),
    # Groq (free tier has nominal costs)
    "llama-3.3-70b-versatile": (0.59e-6, 0.79e-6),
    "llama-3.1-8b-instant": (0.05e-6, 0.08e-6),
    "mixtral-8x7b-32768": (0.24e-6, 0.24e-6),
    # Ollama (local, zero cost)
    "llama3.1": (0.0, 0.0),
    "llama3.2": (0.0, 0.0),
    "mistral": (0.0, 0.0),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate cost in USD for a given model and token counts."""
    rates = MODEL_COSTS.get(model)
    if rates is None:
        return 0.0
    input_rate, output_rate = rates
    return prompt_tokens * input_rate + completion_tokens * output_rate
