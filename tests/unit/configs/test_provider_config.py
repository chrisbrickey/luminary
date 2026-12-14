"""Tests for environment-driven provider selection."""

import pytest
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.configs.common import DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING_MODEL
from src.configs.provider_config import (
    DEFAULT_OLLAMA_HOST,
    build_embeddings_from_env,
    build_llm_from_env,
)

CUSTOM_HOST = "http://example.com:1234"
CUSTOM_MODEL = "test-model"
TEST_KEY = "test-key"


def test_defaults_are_local_ollama_with_current_models() -> None:
    llm = build_llm_from_env()
    embeddings = build_embeddings_from_env()

    assert isinstance(llm, ChatOllama)
    assert isinstance(embeddings, OllamaEmbeddings)
    assert llm.model == DEFAULT_CHAT_MODEL
    assert embeddings.model == DEFAULT_EMBEDDING_MODEL
    assert llm.base_url == DEFAULT_OLLAMA_HOST
    assert embeddings.base_url == DEFAULT_OLLAMA_HOST


def test_ollama_host_override_applies_to_chat_and_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", CUSTOM_HOST + "/")

    assert build_llm_from_env().base_url == CUSTOM_HOST  # type: ignore[attr-defined]
    assert build_embeddings_from_env().base_url == CUSTOM_HOST  # type: ignore[attr-defined]


def test_api_key_is_sent_as_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_API_KEY", TEST_KEY)
    expected = {"headers": {"Authorization": f"Bearer {TEST_KEY}"}}

    assert build_llm_from_env().client_kwargs == expected  # type: ignore[attr-defined]
    assert build_embeddings_from_env().client_kwargs == expected  # type: ignore[attr-defined]


def test_no_auth_header_without_api_key() -> None:
    assert build_llm_from_env().client_kwargs == {"headers": {}}  # type: ignore[attr-defined]


def test_model_names_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", CUSTOM_MODEL)
    monkeypatch.setenv("EMBEDDING_MODEL", CUSTOM_MODEL + "-embed")

    assert build_llm_from_env().model == CUSTOM_MODEL  # type: ignore[attr-defined]
    assert build_embeddings_from_env().model == CUSTOM_MODEL + "-embed"  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("variable", "builder"),
    [("LLM_PROVIDER", build_llm_from_env), ("EMBEDDING_PROVIDER", build_embeddings_from_env)],
)
def test_unknown_provider_error_lists_valid_values(
    monkeypatch: pytest.MonkeyPatch, variable: str, builder: object
) -> None:
    monkeypatch.setenv(variable, "not-a-provider")

    with pytest.raises(ValueError, match=r"not-a-provider.*\['ollama'\]"):
        builder()  # type: ignore[operator]
