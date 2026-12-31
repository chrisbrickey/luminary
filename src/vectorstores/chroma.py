"""ChromaDB vectorstore operations for embeddings storage and retrieval."""

from pathlib import Path
from typing import Sequence

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.configs.common import VECTOR_DB_PATH
from src.configs.provider_config import build_embeddings_from_env
from src.configs.vectorstore_config import COLLECTION_NAME
from src.vectorstores.embedding_stamp import (
    EMBEDDING_MODEL_KEY,
    EMBEDDING_PROVIDER_KEY,
    EmbeddingStamp,
    verify_index_embedding_stamp,
)

CORPUS_VERSION_KEY = "corpus_version"


def _get_embeddings_instance(embeddings: Embeddings | None) -> Embeddings:
    """Get embeddings instance, using the env-configured default if none provided.

    Args:
        embeddings: Optional embeddings instance. If None, builds
            embeddings with build_embeddings_from_env().

    Returns:
        Embeddings instance ready to use
    """
    if embeddings is None:
        return build_embeddings_from_env()
    return embeddings


def _extract_and_validate_chunk_ids(chunks: Sequence[Document]) -> list[str]:
    """Extract chunk IDs from documents, validating all chunks have IDs.

    Args:
        chunks: Sequence of Document chunks to extract IDs from

    Returns:
        List of chunk_id strings in same order as input chunks

    Raises:
        ValueError: If any chunk is missing 'chunk_id' in metadata
    """
    chunk_ids = []
    for chunk in chunks:
        chunk_id = chunk.metadata.get("chunk_id")
        if not chunk_id:
            raise ValueError(
                f"Chunk missing 'chunk_id' in metadata: {chunk.metadata}"
            )
        chunk_ids.append(chunk_id)
    return chunk_ids


def _merge_collection_metadata(persist_path: Path, collection_name: str, updates: dict[str, str]) -> None:
    """Merge the given keys into the collection metadata, keeping other keys."""
    collection = chromadb.PersistentClient(path=str(persist_path)).get_collection(collection_name)
    collection.modify(metadata={**(collection.metadata or {}), **updates})


def embed_and_store(
    chunks: Sequence[Document],
    collection_name: str = COLLECTION_NAME,
    embeddings: Embeddings | None = None,
    persist_directory: Path | None = None,
    corpus_version: str | None = None,
    embedding_stamp: EmbeddingStamp | None = None,
) -> Chroma:
    """Embed chunks and store them in ChromaDB with idempotent IDs.

    Args:
        chunks: List of Document chunks to embed and store. Each chunk must
            have a 'chunk_id' in its metadata.
        collection_name: Name of the ChromaDB collection (default: COLLECTION_NAME)
        embeddings: Embeddings instance to use. If None, defaults to
            build_embeddings_from_env()
        persist_directory: Where Chroma persists. If None, uses VECTOR_DB_PATH
            (resolved at call time).
        corpus_version: If given, recorded in the collection metadata as the
            corpus version this index was built from.
        embedding_stamp: If given, checked against the existing index before
            writing, then recorded in the collection metadata.

    Returns:
        Chroma vectorstore instance containing the embedded chunks

    Raises:
        ValueError: If any chunk is missing 'chunk_id' in metadata
        IndexEmbeddingMismatchError: If embedding_stamp differs from the index's stamp

    Notes:
        - Uses chunk_id as document ID for idempotent upserts on re-run
        - Re-running with same chunks will update existing embeddings, not duplicate
    """
    embeddings_instance = _get_embeddings_instance(embeddings)
    chunk_ids = _extract_and_validate_chunk_ids(chunks)

    persist_path = VECTOR_DB_PATH if persist_directory is None else persist_directory

    if embedding_stamp is not None:
        verify_index_embedding_stamp(embedding_stamp, collection_name, persist_path)

    # Create vectorstore with explicit IDs for idempotent upserts
    vectorstore = Chroma.from_documents(
        documents=list(chunks),
        embedding=embeddings_instance,
        ids=chunk_ids,
        collection_name=collection_name,
        persist_directory=str(persist_path),
    )

    updates: dict[str, str] = {}
    if corpus_version is not None:
        updates[CORPUS_VERSION_KEY] = corpus_version
    if embedding_stamp is not None:
        updates[EMBEDDING_PROVIDER_KEY] = embedding_stamp.provider
        updates[EMBEDDING_MODEL_KEY] = embedding_stamp.model
    if updates:
        _merge_collection_metadata(persist_path, collection_name, updates)

    return vectorstore
