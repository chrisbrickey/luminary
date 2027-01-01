"""Tests for environment-driven provider selection."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Callable

import httpx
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

MISTRAL = "mistral"
OLLAMA = "ollama"
OLLAMA_CHAT_MODEL = "mistral"
OLLAMA_EMBEDDING_MODEL = "bge-m3"
MISTRAL_CHAT_MODEL = "mistral-small-2603"
MISTRAL_EMBEDDING_MODEL = "mistral-embed-2312"
MISTRAL_KEY_VAR = "MISTRAL_API_KEY"

Builder = Callable[[], BaseChatModel | Embeddings]
BUILDERS_BY_PROVIDER_VAR = [
    ("LLM_PROVIDER", build_llm_from_env),
    ("EMBEDDING_PROVIDER", build_embeddings_from_env),
]


@pytest.fixture(autouse=True)
def offline_mistral_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any HuggingFace tokenizer download fail offline, as the gated repo does without HF_TOKEN."""
    import langchain_mistralai.embeddings as mistral_embeddings

    class _OfflineTokenizer:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> object:
            raise OSError("tokenizer download disabled in unit tests")

    monkeypatch.setattr(mistral_embeddings, "Tokenizer", _OfflineTokenizer)


@pytest.fixture
def mistral_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a fake Mistral API key."""
    monkeypatch.setenv(MISTRAL_KEY_VAR, TEST_KEY)


def _mistral_classes() -> tuple[type, type]:
    """Import the Mistral classes lazily so a missing package fails only Mistral tests."""
    from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings

    return ChatMistralAI, MistralAIEmbeddings


# --- Per-provider default models ---


def test_default_models_are_pinned_per_provider() -> None:
    assert DEFAULT_CHAT_MODELS == {
        LLMProvider.OLLAMA: OLLAMA_CHAT_MODEL,
        LLMProvider.MISTRAL: MISTRAL_CHAT_MODEL,
    }
    assert DEFAULT_EMBEDDING_MODELS == {
        EmbeddingProvider.OLLAMA: OLLAMA_EMBEDDING_MODEL,
        EmbeddingProvider.MISTRAL: MISTRAL_EMBEDDING_MODEL,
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
    assert f"'{MISTRAL}'" in str(error.value)


# --- Mistral ---


def test_mistral_parses_for_chat_and_embedding_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", MISTRAL)
    monkeypatch.setenv("EMBEDDING_PROVIDER", MISTRAL)

    assert get_llm_provider() == LLMProvider(MISTRAL)
    assert get_embedding_provider() == EmbeddingProvider(MISTRAL)


def test_mistral_provider_resolves_pinned_default_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", MISTRAL)
    monkeypatch.setenv("EMBEDDING_PROVIDER", MISTRAL)

    assert get_llm_model() == MISTRAL_CHAT_MODEL
    assert get_embedding_model() == MISTRAL_EMBEDDING_MODEL


def test_explicit_models_override_mistral_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", MISTRAL)
    monkeypatch.setenv("EMBEDDING_PROVIDER", MISTRAL)
    monkeypatch.setenv("LLM_MODEL", CUSTOM_MODEL)
    monkeypatch.setenv("EMBEDDING_MODEL", CUSTOM_EMBED_MODEL)

    assert get_llm_model() == CUSTOM_MODEL
    assert get_embedding_model() == CUSTOM_EMBED_MODEL


@pytest.mark.parametrize(("variable", "builder"), BUILDERS_BY_PROVIDER_VAR)
def test_mistral_without_api_key_fails_naming_the_key(
    monkeypatch: pytest.MonkeyPatch, variable: str, builder: Builder
) -> None:
    monkeypatch.setenv(variable, MISTRAL)

    with pytest.raises(ValueError, match=MISTRAL_KEY_VAR):
        builder()


@pytest.mark.usefixtures("mistral_key")
def test_mistral_chat_uses_pinned_model_determinism_settings_and_response_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", MISTRAL)

    llm = build_llm_from_env()

    chat_class, _ = _mistral_classes()
    assert isinstance(llm, chat_class)
    assert llm.model == MISTRAL_CHAT_MODEL  # type: ignore[attr-defined]
    assert llm.temperature == DEFAULT_TEMPERATURE  # type: ignore[attr-defined]
    assert llm.random_seed == DEFAULT_LLM_SEED  # type: ignore[attr-defined]
    assert llm.max_tokens == common.DEFAULT_MAX_RESPONSE_TOKENS  # type: ignore[attr-defined]


@pytest.mark.usefixtures("mistral_key")
def test_mistral_embeddings_use_pinned_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", MISTRAL)

    embeddings = build_embeddings_from_env()

    _, embeddings_class = _mistral_classes()
    assert isinstance(embeddings, embeddings_class)
    assert embeddings.model == MISTRAL_EMBEDDING_MODEL  # type: ignore[attr-defined]


@pytest.mark.usefixtures("mistral_key")
@pytest.mark.filterwarnings("error::UserWarning")
def test_mistral_embeddings_build_without_tokenizer_download_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", MISTRAL)

    build_embeddings_from_env()  # The failed-download fallback warns, which this test turns into an error


@pytest.mark.usefixtures("mistral_key")
def test_mistral_chat_with_default_embeddings_stays_on_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", MISTRAL)

    llm = build_llm_from_env()
    embeddings = build_embeddings_from_env()

    chat_class, _ = _mistral_classes()
    assert isinstance(llm, chat_class)
    assert llm.model == MISTRAL_CHAT_MODEL  # type: ignore[attr-defined]
    assert isinstance(embeddings, OllamaEmbeddings)
    assert embeddings.model == OLLAMA_EMBEDDING_MODEL


# --- Mistral chat retries ---

SAMPLE_PROMPT = "sample-prompt"
SAMPLE_ANSWER = "sample-text"
RATE_LIMITED = 429
BAD_REQUEST = 400
CHAT_COMPLETION_BODY = {
    "id": "item_001",
    "object": "chat.completion",
    "model": MISTRAL_CHAT_MODEL,
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": SAMPLE_ANSWER}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def fake_mistral_http(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[int]], list[httpx.Request]]:
    """Answer HTTP requests with the given status codes in order, offline; returns the requests seen."""

    def _queue(statuses: list[int]) -> list[httpx.Request]:
        seen: list[httpx.Request] = []
        pending = list(statuses)

        def _handle(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            seen.append(request)
            status = pending.pop(0) if pending else BAD_REQUEST
            if status == 200:
                return httpx.Response(200, json=CHAT_COMPLETION_BODY, request=request)
            # Retry-After 0 lets a retry that honors it run without waiting
            return httpx.Response(status, headers={"Retry-After": "0"}, json={"message": "sample-text"}, request=request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _handle)
        return seen

    return _queue


@pytest.mark.usefixtures("mistral_key")
def test_mistral_chat_retries_after_rate_limit(
    monkeypatch: pytest.MonkeyPatch, fake_mistral_http: Callable[[list[int]], list[httpx.Request]]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", MISTRAL)
    seen = fake_mistral_http([RATE_LIMITED, 200])

    response = build_llm_from_env().invoke(SAMPLE_PROMPT)

    assert response.text == SAMPLE_ANSWER
    assert len(seen) == 2


@pytest.mark.usefixtures("mistral_key")
def test_mistral_chat_does_not_retry_bad_request(
    monkeypatch: pytest.MonkeyPatch, fake_mistral_http: Callable[[list[int]], list[httpx.Request]]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", MISTRAL)
    seen = fake_mistral_http([BAD_REQUEST, 200])

    with pytest.raises(httpx.HTTPStatusError):
        build_llm_from_env().invoke(SAMPLE_PROMPT)

    assert len(seen) == 1
