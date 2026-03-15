"""Tests for Usage dataclass, cost estimation, and agent usage tracking."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentlite.costs import MODEL_COSTS, estimate_cost
from agentlite.types import Message, Usage


class TestUsageDataclass:
    def test_defaults(self):
        u = Usage()
        assert u.prompt_tokens == 0
        assert u.completion_tokens == 0
        assert u.total_tokens == 0
        assert u.estimated_cost == 0.0

    def test_creation(self):
        u = Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30, estimated_cost=0.5)
        assert u.prompt_tokens == 10
        assert u.completion_tokens == 20
        assert u.total_tokens == 30
        assert u.estimated_cost == 0.5

    def test_addition(self):
        a = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, estimated_cost=0.1)
        b = Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30, estimated_cost=0.2)
        c = a + b
        assert c.prompt_tokens == 30
        assert c.completion_tokens == 15
        assert c.total_tokens == 45
        assert c.estimated_cost == pytest.approx(0.3)

    def test_frozen(self):
        u = Usage()
        with pytest.raises(AttributeError):
            u.prompt_tokens = 5  # type: ignore[misc]


class TestEstimateCost:
    def test_known_model(self):
        cost = estimate_cost("gpt-4o", 1000, 500)
        input_rate, output_rate = MODEL_COSTS["gpt-4o"]
        expected = 1000 * input_rate + 500 * output_rate
        assert cost == pytest.approx(expected)

    def test_unknown_model_returns_zero(self):
        assert estimate_cost("unknown-model-xyz", 1000, 500) == 0.0

    def test_zero_tokens(self):
        assert estimate_cost("gpt-4o", 0, 0) == 0.0

    def test_local_model_free(self):
        assert estimate_cost("llama3.1", 10000, 5000) == 0.0


class TestAgentUsageTracking:
    def _make_agent(self, provider):
        from agentlite.agent import Agent
        return Agent(provider=provider)

    def test_initial_usage_is_none(self):
        provider = MagicMock()
        agent = self._make_agent(provider)
        assert agent.last_usage is None
        assert agent.total_usage.total_tokens == 0

    def test_usage_accumulated_after_run(self):
        provider = MagicMock()
        provider.chat.return_value = Message.assistant(content="Hello!")
        provider.last_usage = Usage(
            prompt_tokens=10, completion_tokens=5, total_tokens=15, estimated_cost=0.01
        )
        agent = self._make_agent(provider)
        agent.run("Hi")
        assert agent.last_usage is not None
        assert agent.last_usage.prompt_tokens == 10
        assert agent.total_usage.total_tokens == 15

    def test_usage_accumulates_across_calls(self):
        provider = MagicMock()
        provider.chat.return_value = Message.assistant(content="Reply")
        provider.last_usage = Usage(
            prompt_tokens=10, completion_tokens=5, total_tokens=15, estimated_cost=0.01
        )
        agent = self._make_agent(provider)
        agent.run("First")
        agent.run("Second")
        assert agent.total_usage.total_tokens == 30
        assert agent.total_usage.estimated_cost == pytest.approx(0.02)

    def test_reset_clears_usage(self):
        provider = MagicMock()
        provider.chat.return_value = Message.assistant(content="Reply")
        provider.last_usage = Usage(
            prompt_tokens=10, completion_tokens=5, total_tokens=15, estimated_cost=0.01
        )
        agent = self._make_agent(provider)
        agent.run("Hi")
        agent.reset()
        assert agent.last_usage is None
        assert agent.total_usage.total_tokens == 0

    def test_no_usage_when_provider_lacks_attribute(self):
        provider = MagicMock(spec=["chat", "achat"])  # no last_usage attr
        provider.chat.return_value = Message.assistant(content="Reply")
        agent = self._make_agent(provider)
        agent.run("Hi")
        assert agent.last_usage is None
        assert agent.total_usage.total_tokens == 0
