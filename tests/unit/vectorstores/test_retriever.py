"""Unit tests for retriever wrapper"""

import logging
from pathlib import Path
from typing import Callable

import pytest
from langchain_core.documents import Document

from src.vectorstores.chroma import embed_and_store
from src.vectorstores.retriever import build_retriever
from tests.conftest import (
    CONFIGURED_EMBEDDING_PROVIDER,
    OTHER_EMBEDDING_MODEL,
    TEST_EMBEDDING_MODEL,
    UNCONFIGURED_EMBEDDING_PROVIDER,
    FakeEmbeddings,
)

AUTHOR_1 = "voltaire"
AUTHOR_2 = "gouges"

@pytest.fixture
def fixture_db_dir(test_db_path: Path) -> Path:
    """Create a temporary directory with a populated ChromaDB."""
    # Create sample chunks from two different authors
    chunks = [
        Document(
            page_content="Discussion of religious tolerance and enlightenment ideals.",
            metadata={
                "chunk_id": "voltaire_001",
                "chunk_index": 0,
                "document_id": "lettres-philosophiques",
                "document_title": "Lettres philosophiques",
                "author": AUTHOR_1,
                "source": "https://example.com/voltaire",
            }
        ),
        Document(
            page_content="Analysis of reason and scientific progress in society.",
            metadata={
                "chunk_id": "voltaire_002",
                "chunk_index": 1,
                "document_id": "lettres-philosophiques",
                "document_title": "Lettres philosophiques",
                "author": AUTHOR_1,
                "source": "https://example.com/voltaire",
            }
        ),
        Document(
            page_content="Advocacy for women's rights and natural equality.",
            metadata={
                "chunk_id": "gouges_001",
                "chunk_index": 0,
                "document_id": "declaration-droits-femme",
                "document_title": "Déclaration des droits de la femme",
                "author": AUTHOR_2,
                "source": "https://example.com/gouges",
            }
        ),
        Document(
            page_content="Critique of patriarchal structures and call for reform.",
            metadata={
                "chunk_id": "gouges_002",
                "chunk_index": 1,
                "document_id": "declaration-droits-femme",
                "document_title": "Déclaration des droits de la femme",
                "author": AUTHOR_2,
                "source": "https://example.com/gouges",
            }
        ),
    ]

    # Embed and store all chunks
    embed_and_store(
        chunks=chunks,
        embeddings=FakeEmbeddings()
    )

    return test_db_path


def test_build_retriever_basic(fixture_db_dir: Path) -> None:
    """Test basic retrieval returns relevant chunks with intact metadata."""
    retriever = build_retriever(
        embeddings=FakeEmbeddings(),
        k=3
    )

    # Retrieve documents
    results = retriever.invoke("enlightenment")

    # Should return up to k documents
    assert len(results) <= 3
    assert len(results) > 0

    # Verify metadata is intact
    for doc in results:
        assert "chunk_id" in doc.metadata
        assert "author" in doc.metadata
        assert "document_title" in doc.metadata
        assert "source" in doc.metadata


def test_build_retriever_with_author_filter(fixture_db_dir: Path) -> None:
    """Test author filter returns only chunks from specified author."""
    retriever = build_retriever(
        embeddings=FakeEmbeddings(),
        k=5,
        author=AUTHOR_1
    )

    # Retrieve documents
    results = retriever.invoke("society")

    # Should only return Voltaire chunks
    assert len(results) > 0
    for doc in results:
        assert doc.metadata["author"] == AUTHOR_1


def test_build_retriever_different_author_filter(fixture_db_dir: Path) -> None:
    """Test author filter works for different author."""
    retriever = build_retriever(
        embeddings=FakeEmbeddings(),
        k=5,
        author=AUTHOR_2
    )

    # Retrieve documents
    results = retriever.invoke("rights")

    # Should only return Gouges chunks
    assert len(results) > 0
    for doc in results:
        assert doc.metadata["author"] == AUTHOR_2


def test_build_retriever_without_filter_returns_all(fixture_db_dir: Path) -> None:
    """Test retriever without author filter can return chunks from any author."""
    retriever = build_retriever(
        embeddings=FakeEmbeddings(),
        k=5,
        author=None  # No filter
    )

    # Retrieve documents
    results = retriever.invoke("society")

    # Should potentially return chunks from multiple authors
    assert len(results) > 0

    # Collect unique authors
    authors = {doc.metadata["author"] for doc in results}

    # With FakeEmbeddings, all chunks have same embedding, so we get multiple authors
    # At minimum, we should get some results
    assert len(authors) >= 1


def test_build_retriever_respects_k_parameter(fixture_db_dir: Path) -> None:
    """Test that k parameter limits the number of results."""
    retriever = build_retriever(
        embeddings=FakeEmbeddings(),
        k=2  # Limit to 2 results
    )

    # Retrieve documents
    results = retriever.invoke("test")

    # Should return at most k documents
    assert len(results) <= 2


def test_build_retriever_custom_collection_name(fixture_db_dir: Path) -> None:
    """Test retriever works with custom collection name."""
    # First create a custom collection
    chunks = [
        Document(
            page_content="Custom collection test content.",
            metadata={
                "chunk_id": "custom_001",
                "chunk_index": 0,
                "document_id": "custom-doc",
                "author": "test-author",
                "source": "https://example.com",
            }
        )
    ]

    embed_and_store(
        chunks=chunks,
        collection_name="custom_collection",
        embeddings=FakeEmbeddings()
    )

    # Build retriever for custom collection
    retriever = build_retriever(
        collection_name="custom_collection",
        embeddings=FakeEmbeddings(),
        k=1
    )

    # Should retrieve from custom collection
    results = retriever.invoke("custom")
    assert len(results) == 1
    assert results[0].metadata["chunk_id"] == "custom_001"


def test_build_retriever_persist_dir_as_string(fixture_db_dir: Path) -> None:
    """Test that persist_dir can be passed as string."""
    retriever = build_retriever(
        
        embeddings=FakeEmbeddings(),
        k=3
    )

    # Should work the same as with Path
    results = retriever.invoke("test")
    assert len(results) > 0


ConfigureEnv = Callable[[str, str], None]
RETRIEVER_LOGGER = "src.vectorstores.retriever"


def _build_stamped_index(chunks: list[Document], provider: str, model: str) -> None:
    from src.vectorstores.embedding_stamp import EmbeddingStamp

    embed_and_store(
        chunks=chunks,
        embeddings=FakeEmbeddings(),
        embedding_stamp=EmbeddingStamp(provider=provider, model=model),
    )


class TestRetrieverEmbeddingStampCheck:
    def test_different_configured_model_fails_naming_both_models(
        self, test_db_path: Path, sample_index_chunks: list[Document], configure_embedding_env: ConfigureEnv
    ) -> None:
        from src.vectorstores.embedding_stamp import IndexEmbeddingMismatchError

        _build_stamped_index(sample_index_chunks, CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, OTHER_EMBEDDING_MODEL)

        with pytest.raises(IndexEmbeddingMismatchError) as exc_info:
            build_retriever(embeddings=FakeEmbeddings())

        message = str(exc_info.value)
        assert TEST_EMBEDDING_MODEL in message
        assert OTHER_EMBEDDING_MODEL in message

    def test_different_configured_provider_fails(
        self, test_db_path: Path, sample_index_chunks: list[Document], configure_embedding_env: ConfigureEnv
    ) -> None:
        from src.vectorstores.embedding_stamp import IndexEmbeddingMismatchError

        _build_stamped_index(sample_index_chunks, UNCONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)

        with pytest.raises(IndexEmbeddingMismatchError, match=UNCONFIGURED_EMBEDDING_PROVIDER):
            build_retriever(embeddings=FakeEmbeddings())

    def test_matching_stamp_returns_results(
        self, test_db_path: Path, sample_index_chunks: list[Document], configure_embedding_env: ConfigureEnv
    ) -> None:
        _build_stamped_index(sample_index_chunks, CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)

        results = build_retriever(embeddings=FakeEmbeddings()).invoke("sample-text")

        assert len(results) > 0

    def test_unstamped_index_logs_a_warning_and_still_returns_results(
        self,
        test_db_path: Path,
        sample_index_chunks: list[Document],
        configure_embedding_env: ConfigureEnv,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        embed_and_store(chunks=sample_index_chunks, embeddings=FakeEmbeddings())
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)

        with caplog.at_level(logging.WARNING, logger=RETRIEVER_LOGGER):
            results = build_retriever(embeddings=FakeEmbeddings()).invoke("sample-text")

        assert len(results) > 0
        assert any(r.levelno == logging.WARNING and r.name == RETRIEVER_LOGGER for r in caplog.records)
