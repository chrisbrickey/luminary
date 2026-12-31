"""Build a LangChain retriever backed by an existing ChromaDB collection."""

import logging
from typing import Any

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

from src.configs.common import VECTOR_DB_PATH
from src.configs.provider_config import build_embeddings_from_env
from src.configs.vectorstore_config import COLLECTION_NAME, DEFAULT_K
from src.vectorstores.embedding_stamp import (
    configured_embedding_stamp,
    read_index_embedding_stamp,
    verify_embedding_stamp,
)

logger = logging.getLogger(__name__)


def build_retriever(
    collection_name: str = COLLECTION_NAME,
    embeddings: Embeddings | None = None,
    k: int = DEFAULT_K,
    author: str | None = None,
) -> VectorStoreRetriever:
    """Build a retriever from an existing ChromaDB vectorstore.

    Args:
        collection_name: Name of the ChromaDB collection (default: COLLECTION_NAME)
        embeddings: Embeddings instance to use. If None, defaults to
            build_embeddings_from_env()
        k: Number of documents to retrieve (default: DEFAULT_K)
        author: Optional author filter. If provided, only chunks from this
            author will be retrieved using ChromaDB metadata filtering

    Returns:
        VectorStoreRetriever configured with the specified parameters

    Raises:
        IndexEmbeddingMismatchError: If the index was built with different embeddings

    Notes:
        - Author filtering is applied at the ChromaDB level, not post-retrieval
        - The author field in metadata must match exactly (case-sensitive)
    """
    # Use env-configured embeddings as default if none provided
    if embeddings is None:
        embeddings = build_embeddings_from_env()

    logger.debug(
        "Opening database collection '%s' at %s (k=%d, author=%r)",
        collection_name,
        VECTOR_DB_PATH,
        k,
        author,
    )

    # Check before Chroma() opens the collection, which would create it if missing
    index_stamp = read_index_embedding_stamp(collection_name, VECTOR_DB_PATH)
    if index_stamp is None:
        logger.warning(
            "Index collection '%s' has no embedding stamp; cannot confirm it matches the configured embeddings",
            collection_name,
        )
    else:
        verify_embedding_stamp(
            index_stamp,
            configured_embedding_stamp(),
            "Set EMBEDDING_PROVIDER and EMBEDDING_MODEL to match the index, "
            "or point CHROMA_DB_PATH at a new directory and build an index there.",
        )

    # Load existing vectorstore
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_PATH),
    )

    # Build search kwargs with optional author filter
    search_kwargs: dict[str, Any] = {"k": k}
    if author is not None:
        search_kwargs["filter"] = {"author": author}

    # Convert to retriever
    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    return retriever
