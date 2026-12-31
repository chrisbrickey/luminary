"""Unit tests for scripts/embed_and_store.py."""

import logging
from pathlib import Path
from typing import Callable, NamedTuple
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.configs.common import RAW_DATA_PATH
from src.configs.loader_configs import INGEST_CONFIGS
from src.configs.vectorstore_config import COLLECTION_NAME
from src.utils.corpus_manifest import (
    CorpusMismatchError,
    build_manifest,
    compute_corpus_version,
    load_manifest,
    write_manifest,
)
from src.vectorstores.chroma import embed_and_store
from src.vectorstores.embedding_stamp import EmbeddingStamp
from tests.conftest import (
    CONFIGURED_EMBEDDING_PROVIDER,
    OTHER_EMBEDDING_MODEL,
    TEST_EMBEDDING_MODEL,
    FakeEmbeddings,
)

# Test constants
TEST_AUTHOR = "voltaire"
INVALID_AUTHOR = "nonexistent_author"
TEST_DOCUMENT_ID = "voltaire_lettres_philosophiques-1734"

# Test data for helper function tests (not testing defaults)
TEST_INPUT_PATH = "test/input"
TEST_DB_PATH = "test/db"


class PinnedCorpus(NamedTuple):
    raw_path: Path
    manifest_path: Path

    @property
    def cli_args(self) -> list[str]:
        return ["--input-path", str(self.raw_path), "--manifest-path", str(self.manifest_path)]


@pytest.fixture
def pinned_corpus(tmp_path: Path) -> PinnedCorpus:
    """A fake raw page for the test document, with a manifest that matches it."""
    raw_path = tmp_path / "raw"
    document_dir = raw_path / TEST_DOCUMENT_ID
    document_dir.mkdir(parents=True)
    (document_dir / "page_01.json").write_text('{"page_content": "sample-text"}')
    manifest_path = tmp_path / "manifest.json"
    write_manifest(build_manifest(raw_path), manifest_path)
    return PinnedCorpus(raw_path, manifest_path)


def _drift(corpus: PinnedCorpus) -> None:
    """Change the page on disk so it no longer matches the manifest."""
    (corpus.raw_path / TEST_DOCUMENT_ID / "page_01.json").write_text('{"page_content": "changed-text"}')


@pytest.fixture
def sample_documents() -> list[Document]:
    """Create sample documents for testing."""
    return [
        Document(
            page_content="Test content page 1",
            metadata={
                "page_number": 1,
                "author": TEST_AUTHOR,
                "document_id": TEST_DOCUMENT_ID
            }
        ),
        Document(
            page_content="Test content page 2",
            metadata={
                "page_number": 2,
                "author": TEST_AUTHOR,
                "document_id": TEST_DOCUMENT_ID
            }
        ),
    ]


@pytest.fixture
def sample_chunks() -> list[Document]:
    """Create sample chunks for testing."""
    return [
        Document(
            page_content="Test chunk 1",
            metadata={
                "chunk_id": "abc123",
                "chunk_index": 0,
                "document_id": TEST_DOCUMENT_ID,
                "author": TEST_AUTHOR
            }
        ),
        Document(
            page_content="Test chunk 2",
            metadata={
                "chunk_id": "def456",
                "chunk_index": 1,
                "document_id": TEST_DOCUMENT_ID,
                "author": TEST_AUTHOR
            }
        ),
    ]


@pytest.fixture(autouse=True)
def _isolated_index(test_db_path: Path) -> Path:
    """Keep every test away from the real index directory."""
    return test_db_path


class TestEmbedAndStoreMain:
    """Test main() function of embed_and_store script."""

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_author")
    def test_default_arguments(
        self,
        mock_embed: MagicMock,
        mock_provider_check: MagicMock,
    ) -> None:
        """Test main() with default arguments."""
        mock_provider_check.return_value = None
        mock_embed.return_value = 5  # Mock chunk count

        with patch("sys.argv", ["embed_and_store.py"]):
            from scripts.embed_and_store import main
            main()

        # Verify provider check was called
        mock_provider_check.assert_called_once()

        # Verify embed_author called for all authors (since default author is None)
        assert mock_embed.call_count == len(INGEST_CONFIGS)

        # Verify default directories used
        call_args = mock_embed.call_args[0]
        assert call_args[1] == str(RAW_DATA_PATH)  # input_base_path

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_successful_embedding_single_author(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        mock_provider_check: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test successful embedding for a single author."""
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks
        mock_provider_check.return_value = None

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR, *pinned_corpus.cli_args]):
            from scripts.embed_and_store import main
            main()

        # Verify provider check was called
        mock_provider_check.assert_called_once()

        # Verify load was called with the input path
        expected_path = pinned_corpus.raw_path / TEST_DOCUMENT_ID
        mock_load.assert_called_once_with(expected_path)

        # Verify chunk was called with documents
        mock_chunk.assert_called_once_with(sample_documents)

        # Verify embed_and_store was called (db path from environment)
        mock_embed.assert_called_once()
        call_kwargs = mock_embed.call_args[1]
        assert call_kwargs["chunks"] == sample_chunks
        assert call_kwargs["collection_name"] == COLLECTION_NAME

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_default_processes_all_authors(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        mock_provider_check: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test that no --author flag processes all configured authors."""
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks
        mock_provider_check.return_value = None

        with patch("sys.argv", ["embed_and_store.py", *pinned_corpus.cli_args]):
            from scripts.embed_and_store import main
            main()

        # Verify provider check was called
        mock_provider_check.assert_called_once()

        # Should process all authors (currently just voltaire)
        assert mock_load.call_count == len(INGEST_CONFIGS)
        assert mock_chunk.call_count == len(INGEST_CONFIGS)
        assert mock_embed.call_count == len(INGEST_CONFIGS)

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_custom_input_path(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        mock_provider_check: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test using custom input directory."""
        custom_input = str(pinned_corpus.raw_path)
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks
        mock_provider_check.return_value = None

        with patch("sys.argv", [
            "embed_and_store.py",
            "--author", TEST_AUTHOR,
            "--input-path", custom_input,
            "--manifest-path", str(pinned_corpus.manifest_path),
        ]):
            from scripts.embed_and_store import main
            main()

        # Verify load was called with custom input path
        expected_path = Path(custom_input) / TEST_DOCUMENT_ID
        mock_load.assert_called_once_with(expected_path)

    @patch("scripts.embed_and_store.check_providers_or_exit")
    def test_invalid_author_exits_with_error(
        self,
        mock_provider_check: MagicMock,
    ) -> None:
        """Test that invalid author exits with error."""
        mock_provider_check.return_value = None

        with patch("sys.argv", ["embed_and_store.py", "--author", INVALID_AUTHOR]):
            from scripts.embed_and_store import main
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 1

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_file_not_found_exits_with_error(
        self,
        mock_load: MagicMock,
        mock_provider_check: MagicMock,
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test that FileNotFoundError exits with error."""
        mock_provider_check.return_value = None
        mock_load.side_effect = FileNotFoundError("Directory not found")

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR, *pinned_corpus.cli_args]):
            from scripts.embed_and_store import main
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 1

    @patch("scripts.embed_and_store.check_providers_or_exit")
    def test_provider_unavailable_exits_with_error(
        self,
        mock_provider_check: MagicMock,
    ) -> None:
        """Test that an unavailable provider exits with error."""
        # check_providers_or_exit handles the error internally and calls sys.exit(1)
        mock_provider_check.side_effect = SystemExit(1)

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR]):
            from scripts.embed_and_store import main
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 1

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_embedding_exception_exits_with_error(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        mock_provider_check: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test that embedding exception exits with error."""
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks
        mock_provider_check.return_value = None
        mock_embed.side_effect = Exception("Embedding failed")

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR, *pinned_corpus.cli_args]):
            from scripts.embed_and_store import main
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 1


class TestEmbedAndStoreMainEmbeddingStamp:
    """main() refuses a mismatched index before doing any work."""

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_mismatched_index_exits_before_loading_without_traceback(
        self,
        mock_load: MagicMock,
        mock_provider_check: MagicMock,
        sample_index_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
        configure_embedding_env: Callable[[str, str], None],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        embed_and_store(
            chunks=sample_index_chunks,
            embeddings=FakeEmbeddings(),
            embedding_stamp=EmbeddingStamp(provider=CONFIGURED_EMBEDDING_PROVIDER, model=TEST_EMBEDDING_MODEL),
        )
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, OTHER_EMBEDDING_MODEL)

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR, *pinned_corpus.cli_args]):
            from scripts.embed_and_store import main
            with pytest.raises(SystemExit) as exc_info:
                main()

        err = capsys.readouterr().err
        assert exc_info.value.code == 1
        assert TEST_EMBEDDING_MODEL in err
        assert OTHER_EMBEDDING_MODEL in err
        assert "Traceback" not in err
        mock_load.assert_not_called()


class TestEmbedAndStoreMainCorpusPin:
    """main() refuses a drifted or unpinned corpus."""

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_drifted_corpus_exits_non_zero_naming_document(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        mock_provider_check: MagicMock,
        pinned_corpus: PinnedCorpus,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _drift(pinned_corpus)

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR, *pinned_corpus.cli_args]):
            from scripts.embed_and_store import main
            with pytest.raises(SystemExit) as exc_info:
                main()

        assert exc_info.value.code != 0
        assert TEST_DOCUMENT_ID in capsys.readouterr().err
        mock_chunk.assert_not_called()
        mock_embed.assert_not_called()

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_missing_manifest_exits_non_zero_with_refresh_hint(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        mock_provider_check: MagicMock,
        pinned_corpus: PinnedCorpus,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        pinned_corpus.manifest_path.unlink()

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR, *pinned_corpus.cli_args]):
            from scripts.embed_and_store import main
            with pytest.raises(SystemExit) as exc_info:
                main()

        assert exc_info.value.code != 0
        assert "--refresh-manifest" in capsys.readouterr().err
        mock_embed.assert_not_called()

    @patch("scripts.embed_and_store.check_providers_or_exit")
    @patch("scripts.embed_and_store.embed_author")
    def test_manifest_path_flag_is_forwarded(
        self,
        mock_embed_author: MagicMock,
        mock_provider_check: MagicMock,
    ) -> None:
        mock_embed_author.return_value = 1

        with patch("sys.argv", ["embed_and_store.py", "--author", TEST_AUTHOR, "--manifest-path", "test/manifest.json"]):
            from scripts.embed_and_store import main
            main()

        assert Path(mock_embed_author.call_args.kwargs["manifest_path"]) == Path("test/manifest.json")


class TestEmbedAuthor:
    """Test embed_author() helper function."""

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_returns_chunk_count(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test that embed_author returns number of chunks stored."""
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks

        from scripts.embed_and_store import embed_author
        mock_logger = MagicMock()
        num_chunks = embed_author(
            TEST_AUTHOR, str(pinned_corpus.raw_path), mock_logger, manifest_path=pinned_corpus.manifest_path
        )

        assert num_chunks == len(sample_chunks)

    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_invalid_author_raises_value_error(
        self,
        mock_load: MagicMock,
    ) -> None:
        """Test that invalid author raises ValueError."""
        from scripts.embed_and_store import embed_author

        mock_logger = MagicMock()
        with pytest.raises(ValueError, match="Unknown author"):
            embed_author(INVALID_AUTHOR, TEST_INPUT_PATH, mock_logger)

        # Load should not be called for invalid author
        mock_load.assert_not_called()

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_correct_paths_constructed(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test that correct paths are constructed for document loading."""
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks

        custom_input = str(pinned_corpus.raw_path)

        from scripts.embed_and_store import embed_author
        mock_logger = MagicMock()
        embed_author(TEST_AUTHOR, custom_input, mock_logger, manifest_path=pinned_corpus.manifest_path)

        # Verify correct input path
        expected_input = Path(custom_input) / TEST_DOCUMENT_ID
        mock_load.assert_called_once_with(expected_input)

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_drifted_document_raises_before_loading_or_embedding(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test that a drifted document is refused and nothing is loaded, chunked or embedded."""
        from scripts.embed_and_store import embed_author
        from src.utils.corpus_manifest import CorpusMismatchError

        _drift(pinned_corpus)

        with pytest.raises(CorpusMismatchError, match=TEST_DOCUMENT_ID):
            embed_author(
                TEST_AUTHOR, str(pinned_corpus.raw_path), MagicMock(), manifest_path=pinned_corpus.manifest_path
            )

        mock_load.assert_not_called()
        mock_chunk.assert_not_called()
        mock_embed.assert_not_called()

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_missing_manifest_raises_file_not_found(
        self,
        mock_load: MagicMock,
        mock_embed: MagicMock,
        pinned_corpus: PinnedCorpus,
    ) -> None:
        """Test that a missing manifest file stops ingestion before any embedding."""
        from scripts.embed_and_store import embed_author

        pinned_corpus.manifest_path.unlink()

        with pytest.raises(FileNotFoundError):
            embed_author(
                TEST_AUTHOR, str(pinned_corpus.raw_path), MagicMock(), manifest_path=pinned_corpus.manifest_path
            )

        mock_embed.assert_not_called()


class TestEmbedAuthorStampsCorpusVersion:
    """embed_author() hands the manifest's corpus version to the embed step."""

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_embed_receives_the_manifest_version(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
    ) -> None:
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks

        from scripts.embed_and_store import embed_author
        embed_author(TEST_AUTHOR, str(pinned_corpus.raw_path), MagicMock(), manifest_path=pinned_corpus.manifest_path)

        expected = compute_corpus_version(load_manifest(pinned_corpus.manifest_path))
        assert mock_embed.call_args.kwargs["corpus_version"] == expected

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_embed_receives_the_configured_embedding_stamp(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
        configure_embedding_env: Callable[[str, str], None],
    ) -> None:
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)

        from scripts.embed_and_store import embed_author
        embed_author(TEST_AUTHOR, str(pinned_corpus.raw_path), MagicMock(), manifest_path=pinned_corpus.manifest_path)

        expected = EmbeddingStamp(provider=CONFIGURED_EMBEDDING_PROVIDER, model=TEST_EMBEDDING_MODEL)
        assert mock_embed.call_args.kwargs["embedding_stamp"] == expected

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_output_reports_the_embedding_stamp(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        sample_documents: list[Document],
        sample_chunks: list[Document],
        pinned_corpus: PinnedCorpus,
        configure_embedding_env: Callable[[str, str], None],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_load.return_value = sample_documents
        mock_chunk.return_value = sample_chunks
        configure_embedding_env(CONFIGURED_EMBEDDING_PROVIDER, TEST_EMBEDDING_MODEL)
        test_logger = logging.getLogger("test-embed-script")

        from scripts.embed_and_store import embed_author
        with caplog.at_level(logging.INFO, logger=test_logger.name):
            embed_author(TEST_AUTHOR, str(pinned_corpus.raw_path), test_logger, manifest_path=pinned_corpus.manifest_path)

        assert f"{CONFIGURED_EMBEDDING_PROVIDER}/{TEST_EMBEDDING_MODEL}" in caplog.text

    @patch("scripts.embed_and_store.embed_and_store")
    @patch("scripts.embed_and_store.chunk_documents")
    @patch("scripts.embed_and_store.load_documents_from_disk")
    def test_drifted_corpus_embeds_and_stamps_nothing(
        self,
        mock_load: MagicMock,
        mock_chunk: MagicMock,
        mock_embed: MagicMock,
        pinned_corpus: PinnedCorpus,
    ) -> None:
        _drift(pinned_corpus)

        from scripts.embed_and_store import embed_author
        with pytest.raises(CorpusMismatchError):
            embed_author(TEST_AUTHOR, str(pinned_corpus.raw_path), MagicMock(), manifest_path=pinned_corpus.manifest_path)

        mock_embed.assert_not_called()
