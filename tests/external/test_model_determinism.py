"""Test determinism of responses

This pins the determinism promise of `DEFAULT_TEMPERATURE` and `DEFAULT_LLM_SEED`
end-to-end against real Ollama. Using a fixed temperature and seed in the chat path
used produces stable output in the UI and terminal app as well as the evaluation harness.

REQUIREMENTS:
- Ollama must be running: `ollama serve`
- Model must be pulled: `ollama pull mistral`
- ChromaDB must have ingested data: `uv run python scripts/ingest.py --author voltaire`

Run these tests explicitly:
    uv run pytest -m external tests/external/test_model_determinism.py -v -rs
"""

import pytest

from src.chains.chat_chain import build_chain
from src.configs.provider_config import LLMProvider, get_llm_provider

pytestmark = pytest.mark.external

DETERMINISM_QUESTION = "What is tolerance?"

# Mistral API model provider does not return identical output even with a fixed seed
# potentially due to batching activity and floating point rounding issues
NONDETERMINISTIC_LLM_PROVIDERS = frozenset({LLMProvider.MISTRAL})


def test_default_chain_produces_identical_responses_on_repeat_invocation() -> None:
    """Two invocations of the same default chain on the same question can
    produce byte-identical text given that seed and temperature are fixed by configuration.
    This works for local Ollama model provisioning. It does not work for many commercial APIs.

    If this fails with the app configured to use a deterministic model provider
    (like local Ollama), it means that something in the chat chain has regressed.
    """
    provider = get_llm_provider()
    if provider in NONDETERMINISTIC_LLM_PROVIDERS:
        pytest.skip(
            f"LLM_PROVIDER is {provider!s}, which does not return identical output for a fixed seed; "
            "unset LLM_PROVIDER to run this check on Ollama"
        )
    chain = build_chain(author="voltaire")

    response_a = chain.invoke(DETERMINISM_QUESTION)
    response_b = chain.invoke(DETERMINISM_QUESTION)

    assert response_a.text == response_b.text
