"""Corpus version stamp read from the Chroma index."""

from pathlib import Path

import chromadb

from src.configs.common import CORPUS_MANIFEST_PATH, VECTOR_DB_PATH
from src.configs.vectorstore_config import COLLECTION_NAME
from src.utils.corpus_manifest import compute_corpus_version, load_manifest
from src.vectorstores.chroma import CORPUS_VERSION_KEY

RERUN_HINT = "Run `uv run python scripts/embed_and_store.py` to rebuild the index."


class IndexCorpusMismatchError(Exception):
    """Raised when the index is missing, unstamped, or built from a different corpus."""


def read_index_corpus_version(
    collection_name: str = COLLECTION_NAME, persist_directory: Path | None = None
) -> str | None:
    """Return the corpus version stamped on the collection, or None if unstamped."""
    path = VECTOR_DB_PATH if persist_directory is None else persist_directory
    client = chromadb.PersistentClient(path=str(path))
    try:
        collection = client.get_collection(collection_name)
    except Exception as e:  # chromadb raises version-specific not-found errors
        raise IndexCorpusMismatchError(
            f"No index collection '{collection_name}' found at {path}. {RERUN_HINT}"
        ) from e
    version = (collection.metadata or {}).get(CORPUS_VERSION_KEY)
    return str(version) if version is not None else None


def verify_index_corpus_version(
    manifest_path: Path | str = CORPUS_MANIFEST_PATH,
    collection_name: str = COLLECTION_NAME,
    persist_directory: Path | None = None,
) -> str:
    """Return the index corpus version, raising if it differs from the manifest's."""
    index_version = read_index_corpus_version(collection_name, persist_directory)
    if index_version is None:
        raise IndexCorpusMismatchError(f"The index predates corpus versioning (no stamp). {RERUN_HINT}")
    manifest_version = compute_corpus_version(load_manifest(manifest_path))
    if index_version != manifest_version:
        raise IndexCorpusMismatchError(
            f"Index corpus version {index_version} does not match manifest version {manifest_version}. {RERUN_HINT}"
        )
    return index_version
