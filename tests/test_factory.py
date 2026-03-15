"""Tests for the provider factory."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from agentlite.factory import create_provider


class TestCreateProviderByName:
    def test_ollama_no_key_needed(self):
        provider = create_provider("ollama")
        assert provider.model == "llama3.2:3b"

    def test_ollama_model_override(self):
        provider = create_provider("ollama", model="mistral")
        assert provider.model == "mistral"

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown provider 'nope'"):
            create_provider("nope")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    def test_gemini_by_name(self):
        provider = create_provider("gemini")
        assert provider.model == "gemini-2.5-flash"

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-key"})
    def test_groq_by_name(self):
        provider = create_provider("groq")
        assert provider.model == "llama-3.3-70b-versatile"


class TestAutoDetect:
    @patch.dict(os.environ, {"GEMINI_API_KEY": "gkey"}, clear=False)
    def test_detects_gemini(self):
        # Remove other keys to ensure gemini is picked
        env = {k: v for k, v in os.environ.items()
               if k not in ("GROQ_API_KEY", "OPENAI_API_KEY")}
        with patch.dict(os.environ, env, clear=True):
            os.environ["GEMINI_API_KEY"] = "gkey"
            provider = create_provider()
            assert provider.model == "gemini-2.5-flash"

    @patch.dict(os.environ, {"GROQ_API_KEY": "grkey"}, clear=False)
    def test_detects_groq_when_no_gemini(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("GEMINI_API_KEY", "OPENAI_API_KEY")}
        with patch.dict(os.environ, env, clear=True):
            os.environ["GROQ_API_KEY"] = "grkey"
            provider = create_provider()
            assert provider.model == "llama-3.3-70b-versatile"

    def test_no_keys_raises(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY")}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="No provider specified"):
                create_provider()
