"""Embedding provider and model stamp on the Chroma index."""

import re
from pathlib import Path
from typing import Any, Callable

import chromadb
import pytest
from langchain_core.documents import Document

from src.configs.provider_config import get_embedding_model, get_embedding_provider
from src.configs.vectorstore_config import COLLECTION_NAME
from src.vectorstores.chroma import embed_and_store
from src.vectorstores.embedding_stamp import (
    EmbeddingStamp,
    IndexEmbeddingMismatchError,
    configured_embedding_stamp,
    read_index_embedding_stamp,
)
from tests.conftest import (
    CONFIGURED_EMBEDDING_PROVIDER,
    OTHER_EMBEDDING_MODEL,
    TEST_EMBEDDING_MODEL,
    UNCONFIGURED_EMBEDDING_PROVIDER,
    FakeEmbeddings,
)

PROVIDER_KEY = "embedding_provider"
MODEL_KEY = "embedding_model"
OTHER_COLLECTION = "test_other_collection"
REBUILD_HINT = "empty"

STAMP = EmbeddingStamp(provider=CONFIGURED_EMBEDDING_PROVIDER, model=TEST_EMBEDDING_MODEL)
OTHER_MODEL_STAMP = EmbeddingStamp(provider=CONFIGURED_EMBEDDING_PROVIDER, model=OTHER_EMBEDDING_MODEL)
OTHER_PROVIDER_STAMP = EmbeddingStamp(provider=UNCONFIGURED_EMBEDDING_PROVIDER, model=TEST_EMBEDDING_MODEL)

ReadMeta = Callable[..., dict[str, Any]]


def _build(chunks: list[Document], stamp: EmbeddingStamp | None, **kwargs: Any) -> None:
    embed_and_store(chunks=chunks, embeddings=FakeEmbeddings(), embedding_stamp=stamp, **kwargs)


def _stored_ids(db_path: Path) -> set[str]:
    collection = chromadb.PersistentClient(path=str(db_path)).get_collection(COLLECTION_NAME)
    return set(collection.get()["ids"])


class TestEmbedAndStoreEmbeddingStamp:
    def test_records_provider_and_model_in_collection_metadata(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, STAMP)

        metadata = read_collection_metadata(test_db_path)
        assert metadata[PROVIDER_KEY] == CONFIGURED_EMBEDDING_PROVIDER
        assert metadata[MODEL_KEY] == TEST_EMBEDDING_MODEL

    def test_rerun_with_same_stamp_is_idempotent(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, STAMP)
        _build(sample_index_chunks, STAMP)

        metadata = read_collection_metadata(test_db_path)
        assert metadata[MODEL_KEY] == TEST_EMBEDDING_MODEL
        assert _stored_ids(test_db_path) == {c.metadata["chunk_id"] for c in sample_index_chunks}

    def test_different_model_is_refused_naming_both_models_and_the_fix(
        self, test_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        _build(sample_index_chunks, STAMP)

        with pytest.raises(IndexEmbeddingMismatchError) as exc_info:
            _build(sample_index_chunks, OTHER_MODEL_STAMP)

        message = str(exc_info.value)
        assert TEST_EMBEDDING_MODEL in message
        assert OTHER_EMBEDDING_MODEL in message
        assert REBUILD_HINT in message.lower()

    def test_different_provider_with_same_model_is_refused(
        self, test_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        _build(sample_index_chunks, STAMP)

        with pytest.raises(IndexEmbeddingMismatchError):
            _build(sample_index_chunks, OTHER_PROVIDER_STAMP)

    def test_refused_write_leaves_the_index_unchanged(
        self,
        test_db_path: Path,
        sample_index_chunks: list[Document],
        make_test_document: Callable[..., Document],
        read_collection_metadata: ReadMeta,
    ) -> None:
        _build(sample_index_chunks, STAMP)
        ids_before = _stored_ids(test_db_path)
        new_chunk = make_test_document("sample-text three", chunk_id="chunk_003", chunk_index=2)

        with pytest.raises(IndexEmbeddingMismatchError):
            _build([new_chunk], OTHER_MODEL_STAMP)

        assert _stored_ids(test_db_path) == ids_before
        assert read_collection_metadata(test_db_path)[MODEL_KEY] == TEST_EMBEDDING_MODEL

    def test_writing_into_an_unstamped_non_empty_index_is_refused_and_leaves_it_unchanged(
        self,
        test_db_path: Path,
        sample_index_chunks: list[Document],
        make_test_document: Callable[..., Document],
        read_collection_metadata: ReadMeta,
    ) -> None:
        _build(sample_index_chunks, None)
        ids_before = _stored_ids(test_db_path)
        new_chunk = make_test_document("sample-text three", chunk_id="chunk_003", chunk_index=2)

        with pytest.raises(IndexEmbeddingMismatchError) as exc_info:
            _build([new_chunk], STAMP)

        message = str(exc_info.value)
        assert str(test_db_path) in message
        assert REBUILD_HINT in message.lower()
        assert _stored_ids(test_db_path) == ids_before
        assert MODEL_KEY not in read_collection_metadata(test_db_path)

    def test_writing_into_an_empty_unstamped_collection_is_allowed_and_stamps_it(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        chromadb.PersistentClient(path=str(test_db_path)).create_collection(COLLECTION_NAME)

        _build(sample_index_chunks, STAMP)

        assert read_collection_metadata(test_db_path)[MODEL_KEY] == TEST_EMBEDDING_MODEL

    def test_without_stamp_nothing_embedding_related_is_stamped(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, None)

        metadata = read_collection_metadata(test_db_path)
        assert PROVIDER_KEY not in metadata
        assert MODEL_KEY not in metadata

    def test_without_stamp_no_mismatch_check_is_done(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, STAMP)

        _build(sample_index_chunks, None)

        assert read_collection_metadata(test_db_path)[MODEL_KEY] == TEST_EMBEDDING_MODEL


class TestReadIndexEmbeddingStamp:
    def test_returns_the_stamped_provider_and_model(
        self, test_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        _build(sample_index_chunks, STAMP)

        assert read_index_embedding_stamp(persist_directory=test_db_path) == STAMP

    def test_reads_the_named_collection_in_an_explicit_directory(
        self, tmp_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        explicit_dir = tmp_path / "explicit_db"
        _build(sample_index_chunks, OTHER_MODEL_STAMP, collection_name=OTHER_COLLECTION, persist_directory=explicit_dir)

        assert read_index_embedding_stamp(OTHER_COLLECTION, explicit_dir) == OTHER_MODEL_STAMP

    def test_returns_none_for_an_unstamped_collection(
        self, test_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        _build(sample_index_chunks, None)

        assert read_index_embedding_stamp(persist_directory=test_db_path) is None

    def test_returns_none_for_a_missing_collection_without_creating_it(self, test_db_path: Path) -> None:
        assert read_index_embedding_stamp(persist_directory=test_db_path) is None

        names = [c.name for c in chromadb.PersistentClient(path=str(test_db_path)).list_collections()]
        assert COLLECTION_NAME not in names


class TestConfiguredEmbeddingStamp:
    def test_reflects_the_configured_provider_and_model(
        self, configure_embedding_env: Callable[[str, str], None]
    ) -> None:
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)

        assert configured_embedding_stamp() == STAMP

    def test_uses_the_provider_defaults_when_unset(self) -> None:
        stamp = configured_embedding_stamp()

        assert stamp == EmbeddingStamp(provider=get_embedding_provider(), model=get_embedding_model())


class TestVerifyIndexEmbeddingStamp:
    def test_mismatch_names_both_models_and_the_index_directory(
        self, test_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        from src.vectorstores.embedding_stamp import verify_index_embedding_stamp

        _build(sample_index_chunks, STAMP)

        with pytest.raises(IndexEmbeddingMismatchError) as exc_info:
            verify_index_embedding_stamp(OTHER_MODEL_STAMP)

        message = str(exc_info.value)
        assert TEST_EMBEDDING_MODEL in message
        assert OTHER_EMBEDDING_MODEL in message
        assert str(test_db_path) in message

    def test_matching_stamp_passes(self, test_db_path: Path, sample_index_chunks: list[Document]) -> None:
        from src.vectorstores.embedding_stamp import verify_index_embedding_stamp

        _build(sample_index_chunks, STAMP)

        verify_index_embedding_stamp(STAMP)

    def test_missing_index_passes(self, test_db_path: Path) -> None:
        from src.vectorstores.embedding_stamp import verify_index_embedding_stamp

        verify_index_embedding_stamp(STAMP)

    def test_unstamped_non_empty_index_is_refused_naming_the_index_directory(
        self, test_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        from src.vectorstores.embedding_stamp import verify_index_embedding_stamp

        _build(sample_index_chunks, None)

        with pytest.raises(IndexEmbeddingMismatchError, match=re.escape(str(test_db_path))):
            verify_index_embedding_stamp(STAMP)

    def test_ingest_refusal_names_the_index_directory(
        self, test_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        _build(sample_index_chunks, STAMP)

        with pytest.raises(IndexEmbeddingMismatchError, match=re.escape(str(test_db_path))):
            _build(sample_index_chunks, OTHER_MODEL_STAMP)
