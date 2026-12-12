"""The real committed corpus and its manifest."""

from src.configs.common import CORPUS_MANIFEST_PATH, RAW_DATA_PATH
from src.configs.loader_configs import INGEST_CONFIGS
from src.utils.corpus_manifest import compute_corpus_version, load_manifest, verify_document

VERSION_LENGTH = 12


def test_manifest_lists_every_configured_document() -> None:
    manifest = load_manifest(CORPUS_MANIFEST_PATH)

    for author, config in INGEST_CONFIGS.items():
        assert config.document_id in manifest.documents, f"{author} missing from manifest"


def test_committed_pages_verify_against_committed_manifest() -> None:
    manifest = load_manifest(CORPUS_MANIFEST_PATH)

    for config in INGEST_CONFIGS.values():
        verify_document(manifest, RAW_DATA_PATH, config.document_id)


def test_committed_corpus_has_a_version() -> None:
    version = compute_corpus_version(load_manifest(CORPUS_MANIFEST_PATH))

    assert len(version) == VERSION_LENGTH
