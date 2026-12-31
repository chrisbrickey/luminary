"""Common configuration constants used across modules."""

import os
from pathlib import Path

# Tracked raw documents path; Used by scraping and embedding scripts
RAW_DATA_PATH = Path("corpus/raw")

# Hash manifest pinning the raw documents
CORPUS_MANIFEST_PATH = Path("corpus/manifest.json")

def get_vector_db_path() -> Path:
    """Return the vector database path using env variable CHROMA_DB_PATH.
    A blank value falls back to data/chroma_db for local development."""
    return Path(os.getenv("CHROMA_DB_PATH", "").strip() or "data/chroma_db")

VECTOR_DB_PATH = get_vector_db_path()

# Response token cap, above the longest eval answers (about 750 tokens)
DEFAULT_MAX_RESPONSE_TOKENS: int = 1500

# Determinism settings for chat LLM
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_LLM_SEED: int = 42

# Language codes (ISO 639-1)
ENGLISH_ISO_CODE = "en"
FRENCH_ISO_CODE = "fr"
GERMAN_ISO_CODE = "de"
ITALIAN_ISO_CODE = "it"
SPANISH_ISO_CODE = "es"
SWAHILI_ISO_CODE = "sw"

# Default response language (overridden by language detected in user's prompt)
DEFAULT_RESPONSE_LANGUAGE = ENGLISH_ISO_CODE
