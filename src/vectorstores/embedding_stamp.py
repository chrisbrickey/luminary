"""Embedding provider and model stamp on the Chroma index."""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from src.configs.common import VECTOR_DB_PATH
from src.configs.provider_config import get_embedding_model, get_embedding_provider
from src.configs.vectorstore_config import COLLECTION_NAME

EMBEDDING_PROVIDER_KEY = "embedding_provider"
EMBEDDING_MODEL_KEY = "embedding_model"


@dataclass(frozen=True)
class EmbeddingStamp:
    """The embedding provider and model an index was built with."""

    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


class IndexEmbeddingMismatchError(Exception):
    """Raised when the index was built with a different embedding provider or model."""


def _get_collection(collection_name: str, path: Path) -> Collection | None:
    """Return the collection, or None if it does not exist (without creating it)."""
    try:
        return chromadb.PersistentClient(path=str(path)).get_collection(collection_name)
    except Exception:  # chromadb raises version-specific not-found errors
        return None


def read_index_embedding_stamp(
    collection_name: str = COLLECTION_NAME, persist_directory: Path | None = None
) -> EmbeddingStamp | None:
    """Return the stamp on the collection, or None if it is missing or unstamped."""
    path = VECTOR_DB_PATH if persist_directory is None else persist_directory
    collection = _get_collection(collection_name, path)
    if collection is None:
        return None
    metadata = collection.metadata or {}
    provider = metadata.get(EMBEDDING_PROVIDER_KEY)
    model = metadata.get(EMBEDDING_MODEL_KEY)
    if provider is None or model is None:
        return None
    return EmbeddingStamp(provider=str(provider), model=str(model))


def configured_embedding_stamp() -> EmbeddingStamp:
    """Return the stamp for the currently configured embedding provider and model."""
    return EmbeddingStamp(provider=get_embedding_provider().value, model=get_embedding_model())


def verify_embedding_stamp(existing: EmbeddingStamp, configured: EmbeddingStamp, fix_hint: str) -> None:
    """Raise IndexEmbeddingMismatchError if the two stamps differ."""
    if existing != configured:
        raise IndexEmbeddingMismatchError(
            f"Index was built with embeddings {existing} but {configured} is configured. {fix_hint}"
        )


def verify_index_embedding_stamp(
    configured: EmbeddingStamp, collection_name: str = COLLECTION_NAME, persist_directory: Path | None = None
) -> None:
    """Raise if the index has chunks with a different or unknown embedding stamp; an empty or missing index passes."""
    path = VECTOR_DB_PATH if persist_directory is None else persist_directory
    fix_hint = f"Build into an empty index directory by pointing CHROMA_DB_PATH at a new path (current: {path})."
    existing = read_index_embedding_stamp(collection_name, path)
    if existing is not None:
        verify_embedding_stamp(existing, configured, fix_hint)
        return
    # An unstamped index with chunks was built by an unknown model, so adding to it could mix vectors
    collection = _get_collection(collection_name, path)
    if collection is not None and collection.count() > 0:
        raise IndexEmbeddingMismatchError(
            f"Index at {path} has chunks but no embedding stamp, so its embedding model is unknown. {fix_hint}"
        )
