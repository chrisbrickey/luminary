"""Tests for environment-driven provider selection."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Callable

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.configs import common
from src.configs.common import DEFAULT_LLM_SEED, DEFAULT_TEMPERATURE
from src.configs.provider_config import (
    DEFAULT_CHAT_MODELS,
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_OLLAMA_HOST,
    EmbeddingProvider,
    LLMProvider,
    build_embeddings_from_env,
    build_llm_from_env,
    get_embedding_model,
    get_embedding_provider,
    get_llm_model,
    get_llm_provider,
)

CUSTOM_HOST = "http://example.com:1234"
CUSTOM_MODEL = "test-model"
CUSTOM_EMBED_MODEL = "test-model-embed"
TEST_KEY = "test-key"

OLLAMA = "ollama"
OLLAMA_CHAT_MODEL = "mistral"
OLLAMA_EMBEDDING_MODEL = "bge-m3"

Builder = Callable[[], BaseChatModel | Embeddings]
BUILDERS_BY_PROVIDER_VAR = [
    ("LLM_PROVIDER", build_llm_from_env),
    ("EMBEDDING_PROVIDER", build_embeddings_from_env),
]


# --- Per-provider default models ---


def test_default_models_are_pinned_per_provider() -> None:
    assert DEFAULT_CHAT_MODELS == {
        LLMProvider.OLLAMA: OLLAMA_CHAT_MODEL,
    }
    assert DEFAULT_EMBEDDING_MODELS == {
        EmbeddingProvider.OLLAMA: OLLAMA_EMBEDDING_MODEL,
    }


def test_every_provider_has_a_default_model_keyed_by_its_enum() -> None:
    assert set(DEFAULT_CHAT_MODELS) == set(LLMProvider)
    assert set(DEFAULT_EMBEDDING_MODELS) == set(EmbeddingProvider)
    # StrEnum members equal their strings, so the set check alone accepts string keys
    assert all(isinstance(key, LLMProvider) for key in DEFAULT_CHAT_MODELS)
    assert all(isinstance(key, EmbeddingProvider) for key in DEFAULT_EMBEDDING_MODELS)


@pytest.mark.parametrize("defaults", [DEFAULT_CHAT_MODELS, DEFAULT_EMBEDDING_MODELS], ids=["chat", "embedding"])
def test_default_models_are_read_only(defaults: Mapping[StrEnum, str]) -> None:
    with pytest.raises(TypeError):
        defaults[LLMProvider.OLLAMA] = CUSTOM_MODEL  # type: ignore[index]


# --- Defaults (Ollama) ---


def test_defaults_are_local_ollama_with_current_models() -> None:
    llm = build_llm_from_env()
    embeddings = build_embeddings_from_env()

    assert get_llm_provider() == OLLAMA
    assert get_embedding_provider() == OLLAMA
    assert isinstance(llm, ChatOllama)
    assert isinstance(embeddings, OllamaEmbeddings)
    assert llm.model == OLLAMA_CHAT_MODEL
    assert embeddings.model == OLLAMA_EMBEDDING_MODEL
    assert llm.base_url == DEFAULT_OLLAMA_HOST
    assert embeddings.base_url == DEFAULT_OLLAMA_HOST


def test_ollama_chat_uses_determinism_settings_and_response_cap() -> None:
    llm = build_llm_from_env()

    assert llm.temperature == DEFAULT_TEMPERATURE  # type: ignore[attr-defined]
    assert llm.seed == DEFAULT_LLM_SEED  # type: ignore[attr-defined]
    assert llm.num_predict == common.DEFAULT_MAX_RESPONSE_TOKENS  # type: ignore[attr-defined]


def test_explicit_ollama_provider_resolves_ollama_default_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", OLLAMA)
    monkeypatch.setenv("EMBEDDING_PROVIDER", OLLAMA)

    assert get_llm_model() == OLLAMA_CHAT_MODEL
    assert get_embedding_model() == OLLAMA_EMBEDDING_MODEL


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
    monkeypatch.setenv("EMBEDDING_MODEL", CUSTOM_EMBED_MODEL)

    assert build_llm_from_env().model == CUSTOM_MODEL  # type: ignore[attr-defined]
    assert build_embeddings_from_env().model == CUSTOM_EMBED_MODEL  # type: ignore[attr-defined]


@pytest.mark.parametrize(("variable", "builder"), BUILDERS_BY_PROVIDER_VAR)
def test_unknown_provider_error_lists_valid_values(
    monkeypatch: pytest.MonkeyPatch, variable: str, builder: Builder
) -> None:
    monkeypatch.setenv(variable, "not-a-provider")

    with pytest.raises(ValueError, match="not-a-provider") as error:
        builder()

    assert f"'{OLLAMA}'" in str(error.value)
