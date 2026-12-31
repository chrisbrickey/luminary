"""Unit tests for common config module.

Validation that file locations exist is intentionally omitted.
- Config defines intent, not reality.
- Tests at this level would be testing state (the file system), not behavior.
- Errors (e.g. file not found) are handled by the components that
use the configs and error handling is tested at that level.
"""

from pathlib import Path

import pytest

from src.configs import common
from src.configs.common import (
    CORPUS_MANIFEST_PATH,
    RAW_DATA_PATH,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_SEED,
    DEFAULT_TEMPERATURE,
    VECTOR_DB_PATH,
)

DEFAULT_VECTOR_DB_PATH = Path("data/chroma_db")
CUSTOM_VECTOR_DB_PATH = "test-indexes/test-db"


def test_vector_db_path_is_path_instance() -> None:
    """Test that VECTOR_DB_PATH is a Path instance."""
    assert isinstance(VECTOR_DB_PATH, Path)


@pytest.mark.parametrize("raw", ["", "   "], ids=["empty", "whitespace"])
def test_blank_chroma_db_path_falls_back_to_default(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("CHROMA_DB_PATH", raw)

    assert common.get_vector_db_path() == DEFAULT_VECTOR_DB_PATH


def test_unset_chroma_db_path_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHROMA_DB_PATH", raising=False)

    assert common.get_vector_db_path() == DEFAULT_VECTOR_DB_PATH


def test_chroma_db_path_override_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHROMA_DB_PATH", f" {CUSTOM_VECTOR_DB_PATH} ")

    assert common.get_vector_db_path() == Path(CUSTOM_VECTOR_DB_PATH)


def test_raw_data_path_is_tracked_corpus_directory() -> None:
    """Test that RAW_DATA_PATH points to the tracked corpus/raw directory."""
    assert RAW_DATA_PATH == Path("corpus/raw")


def test_corpus_manifest_path_is_next_to_raw_pages() -> None:
    """Test that CORPUS_MANIFEST_PATH points to corpus/manifest.json."""
    assert CORPUS_MANIFEST_PATH == Path("corpus/manifest.json")


def test_default_chat_model_is_string() -> None:
    """Test that DEFAULT_CHAT_MODEL is a string."""
    assert isinstance(DEFAULT_CHAT_MODEL, str)


def test_default_chat_model_is_mistral() -> None:
    """Test that DEFAULT_CHAT_MODEL is set to 'mistral'."""
    assert DEFAULT_CHAT_MODEL == "mistral"


def test_default_embedding_model_is_string() -> None:
    """Test that DEFAULT_EMBEDDING_MODEL is a string."""
    assert isinstance(DEFAULT_EMBEDDING_MODEL, str)


def test_default_embedding_model_is_bge_m3() -> None:
    """Test that DEFAULT_EMBEDDING_MODEL defaults to 'bge-m3' (multilingual)."""
    assert DEFAULT_EMBEDDING_MODEL == "bge-m3"


def test_default_temperature_is_float() -> None:
    """Test that DEFAULT_TEMPERATURE is a float."""
    assert isinstance(DEFAULT_TEMPERATURE, float)


def test_default_temperature_is_zero() -> None:
    """Test that DEFAULT_TEMPERATURE is set to 0.0 for deterministic generation."""
    assert DEFAULT_TEMPERATURE == 0.0


def test_default_llm_seed_is_int() -> None:
    """Test that DEFAULT_LLM_SEED is an int."""
    assert isinstance(DEFAULT_LLM_SEED, int)


def test_default_llm_seed_is_fixed_value() -> None:
    """Test that DEFAULT_LLM_SEED is a fixed value for reproducibility."""
    assert DEFAULT_LLM_SEED == 42
