"""Unit tests for the provider-aware startup check."""

from collections.abc import Callable

import pytest

from src.utils.provider_check import check_providers_available

OLLAMA = "ollama"
MISTRAL = "mistral"
TEST_API_KEY = "test-api-key"
OLLAMA_DOWN_MESSAGE = "test-ollama-unavailable"


def ollama_down() -> None:
    raise RuntimeError(OLLAMA_DOWN_MESSAGE)


def ollama_up() -> None:
    return None


@pytest.fixture
def set_providers(monkeypatch: pytest.MonkeyPatch) -> Callable[[str | None, str | None], None]:
    """Set LLM_PROVIDER and EMBEDDING_PROVIDER; None leaves the default."""

    def _set(llm: str | None, embedding: str | None) -> None:
        if llm is not None:
            monkeypatch.setenv("LLM_PROVIDER", llm)
        if embedding is not None:
            monkeypatch.setenv("EMBEDDING_PROVIDER", embedding)

    return _set


@pytest.fixture
def mistral_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a Mistral API key."""
    monkeypatch.setenv("MISTRAL_API_KEY", TEST_API_KEY)


class TestOllamaProviders:
    @pytest.mark.parametrize(
        ("llm", "embedding"),
        [
            (None, None),
            (OLLAMA, OLLAMA),
            (MISTRAL, None),
            (MISTRAL, OLLAMA),
            (OLLAMA, MISTRAL),
        ],
        ids=["default", "both-ollama", "chat-mistral-embed-default", "chat-mistral-embed-ollama", "chat-ollama-embed-mistral"],
    )
    def test_ollama_failure_propagates_when_any_provider_is_ollama(
        self,
        set_providers: Callable[[str | None, str | None], None],
        mistral_key: None,
        llm: str | None,
        embedding: str | None,
    ) -> None:
        set_providers(llm, embedding)

        with pytest.raises(RuntimeError, match=OLLAMA_DOWN_MESSAGE):
            check_providers_available(ollama_check=ollama_down)

    def test_default_passes_when_ollama_is_up(self) -> None:
        check_providers_available(ollama_check=ollama_up)


class TestMistralProviders:
    def test_both_mistral_with_key_passes_even_when_ollama_is_down(
        self, set_providers: Callable[[str | None, str | None], None], mistral_key: None
    ) -> None:
        set_providers(MISTRAL, MISTRAL)

        check_providers_available(ollama_check=ollama_down)

    @pytest.mark.parametrize(
        ("llm", "embedding"),
        [(MISTRAL, MISTRAL), (MISTRAL, None), (None, MISTRAL)],
        ids=["both-mistral", "chat-mistral-embed-default", "chat-default-embed-mistral"],
    )
    def test_missing_key_fails_naming_the_variable(
        self,
        set_providers: Callable[[str | None, str | None], None],
        llm: str | None,
        embedding: str | None,
    ) -> None:
        set_providers(llm, embedding)

        with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
            check_providers_available(ollama_check=ollama_up)

    def test_blank_key_fails_naming_the_variable(
        self,
        set_providers: Callable[[str | None, str | None], None],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        set_providers(MISTRAL, MISTRAL)
        monkeypatch.setenv("MISTRAL_API_KEY", "   ")

        with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
            check_providers_available(ollama_check=ollama_up)

    def test_mixed_providers_with_key_pass_when_ollama_is_up(
        self, set_providers: Callable[[str | None, str | None], None], mistral_key: None
    ) -> None:
        set_providers(MISTRAL, OLLAMA)

        check_providers_available(ollama_check=ollama_up)
