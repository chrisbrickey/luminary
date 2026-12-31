"""Chat and embedding provider selection from environment variables."""

import os
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.configs.common import (
    DEFAULT_LLM_SEED,
    DEFAULT_MAX_RESPONSE_TOKENS,
    DEFAULT_TEMPERATURE,
)

DEFAULT_OLLAMA_HOST = "http://localhost:11434"


class LLMProvider(StrEnum):
    """Supported chat model providers."""

    OLLAMA = "ollama"


class EmbeddingProvider(StrEnum):
    """Supported embedding providers."""

    OLLAMA = "ollama"


# Default models per provider, read-only.
DEFAULT_CHAT_MODELS: Mapping[LLMProvider, str] = MappingProxyType({
    LLMProvider.OLLAMA: "mistral",
})

# Initial embedding model was nomic-embed-text (768 dimensions); bge-m3 (1024) narrows the gap between languages.
DEFAULT_EMBEDDING_MODELS: Mapping[EmbeddingProvider, str] = MappingProxyType({
    EmbeddingProvider.OLLAMA: "bge-m3",
})

DEFAULT_LLM_PROVIDER = LLMProvider.OLLAMA
DEFAULT_EMBEDDING_PROVIDER = EmbeddingProvider.OLLAMA


def _parse_provider[E: StrEnum](enum_cls: type[E], variable: str, default: E) -> E:
    """Read an enum value from the environment, returning the default when unset."""
    raw = os.getenv(variable, "").strip()
    if not raw:
        return default
    try:
        return enum_cls(raw.lower())
    except ValueError:
        valid = [member.value for member in enum_cls]
        raise ValueError(f"Unknown {variable} {raw!r}. Valid values: {valid}") from None


def get_llm_provider() -> LLMProvider:
    """Return the configured chat provider (env LLM_PROVIDER)."""
    return _parse_provider(LLMProvider, "LLM_PROVIDER", DEFAULT_LLM_PROVIDER)


def get_embedding_provider() -> EmbeddingProvider:
    """Return the configured embedding provider (env EMBEDDING_PROVIDER)."""
    return _parse_provider(EmbeddingProvider, "EMBEDDING_PROVIDER", DEFAULT_EMBEDDING_PROVIDER)


def get_llm_model() -> str:
    """Return the chat model name (env LLM_MODEL), defaulting by chat provider."""
    return os.getenv("LLM_MODEL", "").strip() or DEFAULT_CHAT_MODELS[get_llm_provider()]


def get_embedding_model() -> str:
    """Return the embedding model name (env EMBEDDING_MODEL), defaulting by embedding provider."""
    return os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODELS[get_embedding_provider()]


def get_ollama_host() -> str:
    """Return the Ollama base URL (env OLLAMA_HOST), without a trailing slash."""
    return (os.getenv("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_HOST).rstrip("/")


def get_ollama_auth_headers() -> dict[str, str]:
    """Return a bearer header when OLLAMA_API_KEY is set, else an empty dict."""
    api_key = os.getenv("OLLAMA_API_KEY", "").strip()
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _build_ollama_llm() -> ChatOllama:
    return ChatOllama(
        model=get_llm_model(),
        base_url=get_ollama_host(),
        client_kwargs={"headers": get_ollama_auth_headers()},
        temperature=DEFAULT_TEMPERATURE,
        seed=DEFAULT_LLM_SEED,
        num_predict=DEFAULT_MAX_RESPONSE_TOKENS,
    )


def _build_ollama_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=get_embedding_model(),
        base_url=get_ollama_host(),
        client_kwargs={"headers": get_ollama_auth_headers()},
    )


def build_llm_from_env() -> BaseChatModel:
    """Build the chat model selected by the environment (local Ollama by default)."""
    get_llm_provider()  # Fails fast on unknown values; only Ollama exists today
    return _build_ollama_llm()


def build_embeddings_from_env() -> Embeddings:
    """Build the embeddings selected by the environment (local Ollama by default)."""
    get_embedding_provider()  # Fails fast on unknown values; only Ollama exists today
    return _build_ollama_embeddings()
