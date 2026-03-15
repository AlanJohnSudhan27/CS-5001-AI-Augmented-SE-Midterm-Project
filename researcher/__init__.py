"""Literature Researcher — multi-provider agentlite demo.

Runs a 5-phase research pipeline using multiple LLM providers:
  Phase 1: Plan + Search  (Gemini w/ tools)  -> raw paper data
  Phase 2: Extract + Analyze  (Groq)           -> structured analysis
  Phase 3: Write Draft  (Groq)           -> draft markdown report
  Phase 4: Critique + Improve  (Groq)          -> revised report
  Phase 5: Image + Finalize  (Gemini + Python) -> final report w/ image

Usage:
    python -m researcher "transformer architectures for NLP"
    python -m researcher "reinforcement learning" --output findings.md
    python -m researcher "quantum computing" --planner gemini --critic groq --writer groq
"""

from .pipeline import run_research

__all__ = ["run_research"]
