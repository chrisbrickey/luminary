"""External contract tests for the Mistral API (needs MISTRAL_API_KEY and network)."""

import os

import pytest

from src.configs.provider_config import build_embeddings_from_env, build_llm_from_env

pytestmark = [
    pytest.mark.external,
    pytest.mark.skipif(not os.getenv("MISTRAL_API_KEY"), reason="MISTRAL_API_KEY is not set"),
]

SAMPLE_PROMPT = "Reply with one short sentence."
SAMPLE_TEXT = "sample-text"
MISTRAL_EMBEDDING_DIMENSIONS = 1024


def test_mistral_chat_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    response = build_llm_from_env().invoke(SAMPLE_PROMPT)

    assert response.text.strip()


def test_mistral_embedding_has_1024_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mistral")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    vector = build_embeddings_from_env().embed_query(SAMPLE_TEXT)

    assert len(vector) == MISTRAL_EMBEDDING_DIMENSIONS
