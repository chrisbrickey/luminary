"""Corpus version stamp on the Chroma index."""

from pathlib import Path
from typing import Any, Callable

import pytest
from langchain_core.documents import Document

from src.vectorstores.chroma import embed_and_store
from tests.conftest import CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL, FakeEmbeddings

STAMP_KEY = "corpus_version"
VERSION_OLD = "aaaaaaaaaaaa"
VERSION_NEW = "bbbbbbbbbbbb"
OTHER_COLLECTION = "test_other_collection"
RERUN_HINT = "embed_and_store.py"
PREDATES_PHRASE = "predates corpus versioning"

ReadMeta = Callable[..., dict[str, Any]]
WriteManifest = Callable[[Path, str], str]


def _build(chunks: list[Document], version: str | None, **kwargs: Any) -> None:
    embed_and_store(chunks=chunks, embeddings=FakeEmbeddings(), corpus_version=version, **kwargs)


class TestEmbedAndStoreStamping:
    def test_records_corpus_version_in_collection_metadata(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, VERSION_OLD)

        assert read_collection_metadata(test_db_path)[STAMP_KEY] == VERSION_OLD

    def test_explicit_persist_directory_is_used(
        self, tmp_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        explicit_dir = tmp_path / "explicit_db"

        _build(sample_index_chunks, VERSION_OLD, persist_directory=explicit_dir)

        assert read_collection_metadata(explicit_dir)[STAMP_KEY] == VERSION_OLD

    def test_without_version_nothing_is_stamped(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, None)

        assert STAMP_KEY not in read_collection_metadata(test_db_path)

    def test_rerun_with_same_version_is_idempotent(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, VERSION_OLD)
        _build(sample_index_chunks, VERSION_OLD)

        metadata = read_collection_metadata(test_db_path)
        assert metadata[STAMP_KEY] == VERSION_OLD
        assert list(metadata).count(STAMP_KEY) == 1
        store = embed_and_store(
            chunks=sample_index_chunks, embeddings=FakeEmbeddings(), corpus_version=VERSION_OLD
        )
        assert len(store.get()["ids"]) == len(sample_index_chunks)

    def test_a_different_version_overwrites_the_old_stamp(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        _build(sample_index_chunks, VERSION_OLD)
        _build(sample_index_chunks, VERSION_NEW)

        assert read_collection_metadata(test_db_path)[STAMP_KEY] == VERSION_NEW

    def test_fresh_collection_carries_embedding_provider_and_model_next_to_corpus_version(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        from src.vectorstores.embedding_stamp import EmbeddingStamp

        stamp = EmbeddingStamp(provider=CONFIGURED_EMBEDDING_PROVIDER, model=TEST_EMBEDDING_MODEL)

        _build(sample_index_chunks, VERSION_OLD, embedding_stamp=stamp)

        metadata = read_collection_metadata(test_db_path)
        assert metadata[STAMP_KEY] == VERSION_OLD
        assert metadata["embedding_provider"] == CONFIGURED_EMBEDDING_PROVIDER
        assert metadata["embedding_model"] == TEST_EMBEDDING_MODEL

    def test_existing_collection_metadata_is_preserved(
        self, test_db_path: Path, sample_index_chunks: list[Document], read_collection_metadata: ReadMeta
    ) -> None:
        import chromadb

        from src.configs.vectorstore_config import COLLECTION_NAME

        client = chromadb.PersistentClient(path=str(test_db_path))
        client.create_collection(COLLECTION_NAME, metadata={"note": "sample-text"})

        _build(sample_index_chunks, VERSION_OLD)

        metadata = read_collection_metadata(test_db_path)
        assert metadata["note"] == "sample-text"
        assert metadata[STAMP_KEY] == VERSION_OLD


class TestReadIndexCorpusVersion:
    def test_returns_the_stamped_version(
        self, stamp_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        from src.vectorstores.corpus_stamp import read_index_corpus_version

        _build(sample_index_chunks, VERSION_OLD)

        assert read_index_corpus_version() == VERSION_OLD

    def test_returns_none_for_an_unstamped_collection(
        self, stamp_db_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        from src.vectorstores.corpus_stamp import read_index_corpus_version

        _build(sample_index_chunks, None)

        assert read_index_corpus_version() is None

    def test_reads_the_named_collection_in_an_explicit_directory(
        self, tmp_path: Path, sample_index_chunks: list[Document]
    ) -> None:
        from src.vectorstores.corpus_stamp import read_index_corpus_version

        explicit_dir = tmp_path / "explicit_db"
        _build(sample_index_chunks, VERSION_NEW, collection_name=OTHER_COLLECTION, persist_directory=explicit_dir)

        assert read_index_corpus_version(OTHER_COLLECTION, explicit_dir) == VERSION_NEW

    def test_missing_collection_tells_user_to_run_embed_and_store(self, stamp_db_path: Path) -> None:
        from src.vectorstores.corpus_stamp import IndexCorpusMismatchError, read_index_corpus_version

        with pytest.raises(IndexCorpusMismatchError, match=RERUN_HINT):
            read_index_corpus_version()


class TestVerifyIndexCorpusVersion:
    def test_returns_the_index_version_when_it_matches_the_manifest(
        self, stamp_db_path: Path, tmp_path: Path, sample_index_chunks: list[Document],
        write_test_manifest: WriteManifest,
    ) -> None:
        from src.vectorstores.corpus_stamp import verify_index_corpus_version

        manifest_path = tmp_path / "manifest.json"
        version = write_test_manifest(manifest_path, "aa")
        _build(sample_index_chunks, version)

        assert verify_index_corpus_version(manifest_path=manifest_path) == version

    def test_mismatch_names_both_versions_and_the_fix(
        self, stamp_db_path: Path, tmp_path: Path, sample_index_chunks: list[Document],
        write_test_manifest: WriteManifest,
    ) -> None:
        from src.vectorstores.corpus_stamp import IndexCorpusMismatchError, verify_index_corpus_version

        manifest_path = tmp_path / "manifest.json"
        manifest_version = write_test_manifest(manifest_path, "aa")
        _build(sample_index_chunks, VERSION_OLD)

        with pytest.raises(IndexCorpusMismatchError) as exc_info:
            verify_index_corpus_version(manifest_path=manifest_path)

        message = str(exc_info.value)
        assert VERSION_OLD in message
        assert manifest_version in message
        assert RERUN_HINT in message

    def test_unstamped_index_is_reported_as_predating_versioning(
        self, stamp_db_path: Path, tmp_path: Path, sample_index_chunks: list[Document],
        write_test_manifest: WriteManifest,
    ) -> None:
        from src.vectorstores.corpus_stamp import IndexCorpusMismatchError, verify_index_corpus_version

        manifest_path = tmp_path / "manifest.json"
        write_test_manifest(manifest_path, "aa")
        _build(sample_index_chunks, None)

        with pytest.raises(IndexCorpusMismatchError) as exc_info:
            verify_index_corpus_version(manifest_path=manifest_path)

        assert PREDATES_PHRASE in str(exc_info.value)
        assert RERUN_HINT in str(exc_info.value)

    def test_missing_collection_fails_with_rerun_hint(
        self, stamp_db_path: Path, tmp_path: Path, write_test_manifest: WriteManifest
    ) -> None:
        from src.vectorstores.corpus_stamp import IndexCorpusMismatchError, verify_index_corpus_version

        manifest_path = tmp_path / "manifest.json"
        write_test_manifest(manifest_path, "aa")

        with pytest.raises(IndexCorpusMismatchError, match=RERUN_HINT):
            verify_index_corpus_version(manifest_path=manifest_path)
