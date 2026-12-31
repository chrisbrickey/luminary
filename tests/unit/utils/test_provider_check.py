"""Unit tests for the provider-aware startup check."""

import pytest

from src.utils.provider_check import check_providers_available

OLLAMA = "ollama"
OLLAMA_DOWN_MESSAGE = "test-ollama-unavailable"


def ollama_down() -> None:
    raise RuntimeError(OLLAMA_DOWN_MESSAGE)


def ollama_up() -> None:
    return None


class TestOllamaProviders:
    @pytest.mark.parametrize("explicit", [False, True], ids=["default", "both-ollama"])
    def test_ollama_failure_propagates_when_provider_is_ollama(
        self, monkeypatch: pytest.MonkeyPatch, explicit: bool
    ) -> None:
        if explicit:
            monkeypatch.setenv("LLM_PROVIDER", OLLAMA)
            monkeypatch.setenv("EMBEDDING_PROVIDER", OLLAMA)

        with pytest.raises(RuntimeError, match=OLLAMA_DOWN_MESSAGE):
            check_providers_available(ollama_check=ollama_down)

    def test_default_passes_when_ollama_is_up(self) -> None:
        check_providers_available(ollama_check=ollama_up)
