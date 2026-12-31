"""Startup check that the configured providers are usable."""

from collections.abc import Callable

from src.configs.provider_config import (
    EmbeddingProvider,
    LLMProvider,
    get_embedding_provider,
    get_llm_provider,
)
from src.utils.ollama_health import check_ollama_available


def check_providers_available(ollama_check: Callable[[], None] = check_ollama_available) -> None:
    """Check Ollama is reachable for the configured providers; raise RuntimeError if not."""
    if get_llm_provider() == LLMProvider.OLLAMA or get_embedding_provider() == EmbeddingProvider.OLLAMA:
        ollama_check()
