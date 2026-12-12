"""Unit tests for the corpus manifest utilities."""

import hashlib
import json
from pathlib import Path

import pytest

from src.utils.corpus_manifest import (
    CorpusManifest,
    CorpusMismatchError,
    build_manifest,
    compute_corpus_version,
    load_manifest,
    verify_document,
    write_manifest,
)

DOC_ID = "test-doc-001"
OTHER_DOC_ID = "test-doc-002"
PAGE_1 = "page_01.json"
PAGE_2 = "page_02.json"
CONTENT_1 = '{"page_content": "sample-text-1"}'
CONTENT_2 = '{"page_content": "sample-text-2"}'
CHANGED_CONTENT = '{"page_content": "sample-text-changed"}'
VERSION_LENGTH = 12


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _write_page(raw_path: Path, document_id: str, filename: str, content: str) -> None:
    document_dir = raw_path / document_id
    document_dir.mkdir(parents=True, exist_ok=True)
    (document_dir / filename).write_bytes(content.encode("utf-8"))


@pytest.fixture
def raw_path(tmp_path: Path) -> Path:
    """A fake raw corpus with two documents, two pages in the first."""
    root = tmp_path / "raw"
    _write_page(root, DOC_ID, PAGE_1, CONTENT_1)
    _write_page(root, DOC_ID, PAGE_2, CONTENT_2)
    _write_page(root, OTHER_DOC_ID, PAGE_1, CONTENT_1)
    return root


@pytest.fixture
def manifest(raw_path: Path) -> CorpusManifest:
    return build_manifest(raw_path)


class TestBuildManifest:
    def test_hashes_every_page_of_every_document(self, raw_path: Path) -> None:
        result = build_manifest(raw_path)

        assert result.documents == {
            DOC_ID: {PAGE_1: _sha256(CONTENT_1), PAGE_2: _sha256(CONTENT_2)},
            OTHER_DOC_ID: {PAGE_1: _sha256(CONTENT_1)},
        }

    def test_accepts_string_path(self, raw_path: Path) -> None:
        assert build_manifest(str(raw_path)) == build_manifest(raw_path)

    def test_ignores_files_that_are_not_pages(self, raw_path: Path) -> None:
        (raw_path / DOC_ID / "notes.txt").write_text("sample-text")

        assert "notes.txt" not in build_manifest(raw_path).documents[DOC_ID]

    def test_empty_raw_path_gives_empty_manifest(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()

        assert build_manifest(empty).documents == {}


class TestWriteAndLoadManifest:
    def test_round_trips(self, manifest: CorpusManifest, tmp_path: Path) -> None:
        manifest_path = tmp_path / "manifest.json"

        write_manifest(manifest, manifest_path)

        assert load_manifest(manifest_path) == manifest

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_manifest(tmp_path / "absent.json")

    def test_malformed_json_raises_value_error(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text("not json {")

        with pytest.raises(ValueError):
            load_manifest(manifest_path)

    def test_wrong_shape_raises_value_error(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps({"documents": ["not-a-dict"]}))

        with pytest.raises(ValueError):
            load_manifest(manifest_path)


class TestVerifyDocument:
    def test_passes_silently_when_everything_matches(
        self, manifest: CorpusManifest, raw_path: Path
    ) -> None:
        assert verify_document(manifest, raw_path, DOC_ID) is None

    def test_names_document_and_changed_file(
        self, manifest: CorpusManifest, raw_path: Path
    ) -> None:
        _write_page(raw_path, DOC_ID, PAGE_2, CHANGED_CONTENT)

        with pytest.raises(CorpusMismatchError) as exc_info:
            verify_document(manifest, raw_path, DOC_ID)

        assert DOC_ID in str(exc_info.value)
        assert PAGE_2 in str(exc_info.value)
        assert PAGE_1 not in str(exc_info.value)

    def test_names_file_missing_on_disk(
        self, manifest: CorpusManifest, raw_path: Path
    ) -> None:
        (raw_path / DOC_ID / PAGE_1).unlink()

        with pytest.raises(CorpusMismatchError) as exc_info:
            verify_document(manifest, raw_path, DOC_ID)

        assert DOC_ID in str(exc_info.value)
        assert PAGE_1 in str(exc_info.value)

    def test_names_extra_file_on_disk(
        self, manifest: CorpusManifest, raw_path: Path
    ) -> None:
        _write_page(raw_path, DOC_ID, "page_03.json", CONTENT_1)

        with pytest.raises(CorpusMismatchError) as exc_info:
            verify_document(manifest, raw_path, DOC_ID)

        assert DOC_ID in str(exc_info.value)
        assert "page_03.json" in str(exc_info.value)

    def test_document_absent_from_manifest_raises(
        self, manifest: CorpusManifest, raw_path: Path
    ) -> None:
        with pytest.raises(CorpusMismatchError) as exc_info:
            verify_document(manifest, raw_path, "test-doc-unlisted")

        assert "test-doc-unlisted" in str(exc_info.value)

    def test_other_documents_drift_does_not_fail_this_one(
        self, manifest: CorpusManifest, raw_path: Path
    ) -> None:
        _write_page(raw_path, OTHER_DOC_ID, PAGE_1, CHANGED_CONTENT)

        verify_document(manifest, raw_path, DOC_ID)

    def test_mismatch_error_is_not_a_value_error(self) -> None:
        assert issubclass(CorpusMismatchError, Exception)
        assert not issubclass(CorpusMismatchError, ValueError)


class TestComputeCorpusVersion:
    def test_is_12_char_hex(self, manifest: CorpusManifest) -> None:
        version = compute_corpus_version(manifest)

        assert len(version) == VERSION_LENGTH
        int(version, 16)

    def test_is_deterministic(self, manifest: CorpusManifest) -> None:
        assert compute_corpus_version(manifest) == compute_corpus_version(manifest)

    def test_independent_of_insertion_order(self) -> None:
        forward = CorpusManifest(documents={
            DOC_ID: {PAGE_1: "aa", PAGE_2: "bb"},
            OTHER_DOC_ID: {PAGE_1: "cc"},
        })
        reverse = CorpusManifest(documents={
            OTHER_DOC_ID: {PAGE_1: "cc"},
            DOC_ID: {PAGE_2: "bb", PAGE_1: "aa"},
        })

        assert compute_corpus_version(forward) == compute_corpus_version(reverse)

    @pytest.mark.parametrize(
        "changed",
        [
            {DOC_ID: {PAGE_1: "zz", PAGE_2: "bb"}},  # hash changed
            {DOC_ID: {PAGE_1: "aa", "page_09.json": "bb"}},  # filename changed
            {"test-doc-renamed": {PAGE_1: "aa", PAGE_2: "bb"}},  # document renamed
            {DOC_ID: {PAGE_1: "aa"}},  # file removed
            {DOC_ID: {PAGE_1: "aa", PAGE_2: "bb"}, OTHER_DOC_ID: {PAGE_1: "cc"}},  # doc added
        ],
    )
    def test_changes_when_corpus_changes(self, changed: dict[str, dict[str, str]]) -> None:
        original = CorpusManifest(documents={DOC_ID: {PAGE_1: "aa", PAGE_2: "bb"}})

        assert compute_corpus_version(original) != compute_corpus_version(
            CorpusManifest(documents=changed)
        )
