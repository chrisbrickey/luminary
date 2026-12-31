"""Startup check that the configured providers are usable."""

from collections.abc import Callable

from src.configs.provider_config import (
    EmbeddingProvider,
    LLMProvider,
    get_embedding_provider,
    get_llm_provider,
    get_mistral_api_key,
)
from src.utils.ollama_health import check_ollama_available


def check_providers_available(ollama_check: Callable[[], None] = check_ollama_available) -> None:
    """Check Ollama is reachable and the Mistral key is set for the configured providers; raise RuntimeError if not."""
    llm = get_llm_provider()
    embedding = get_embedding_provider()
    if llm == LLMProvider.OLLAMA or embedding == EmbeddingProvider.OLLAMA:
        ollama_check()
    if llm == LLMProvider.MISTRAL or embedding == EmbeddingProvider.MISTRAL:
        try:
            get_mistral_api_key()
        except ValueError as error:
            raise RuntimeError(str(error)) from None
