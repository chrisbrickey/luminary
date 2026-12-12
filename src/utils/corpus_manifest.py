"""Hash manifest that pins the raw source corpus."""

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field

PAGE_GLOB = "page_*.json"
VERSION_LENGTH = 12


class CorpusManifest(BaseModel):
    """Maps document id to {page filename: sha256 hex digest}."""

    documents: dict[str, dict[str, str]] = Field(default_factory=dict)


class CorpusMismatchError(Exception):
    """Raised when raw pages on disk differ from the manifest."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_document(document_dir: Path) -> dict[str, str]:
    return {page.name: _sha256_file(page) for page in sorted(document_dir.glob(PAGE_GLOB))}


def build_manifest(raw_path: Path | str) -> CorpusManifest:
    """Hash every page of every document directory under raw_path."""
    root = Path(raw_path)
    documents = {d.name: _hash_document(d) for d in sorted(root.iterdir()) if d.is_dir()}
    return CorpusManifest(documents=documents)


def write_manifest(manifest: CorpusManifest, manifest_path: Path | str) -> None:
    """Write the manifest as readable JSON with sorted keys and a trailing newline."""
    text = json.dumps(manifest.model_dump(), indent=2, sort_keys=True)
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def load_manifest(manifest_path: Path | str) -> CorpusManifest:
    """Load a manifest; raises FileNotFoundError if absent, ValueError if invalid."""
    return CorpusManifest.model_validate_json(Path(manifest_path).read_text(encoding="utf-8"))


def verify_document(manifest: CorpusManifest, raw_path: Path | str, document_id: str) -> None:
    """Raise CorpusMismatchError naming each changed, missing, or extra page of the document."""
    expected = manifest.documents.get(document_id)
    if expected is None:
        raise CorpusMismatchError(f"Document {document_id} is not listed in the corpus manifest")

    document_dir = Path(raw_path) / document_id
    actual = _hash_document(document_dir) if document_dir.is_dir() else {}

    problems = [f"{name} (missing)" for name in sorted(expected.keys() - actual.keys())]
    problems += [f"{name} (not in manifest)" for name in sorted(actual.keys() - expected.keys())]
    problems += [f"{name} (changed)" for name in sorted(expected.keys() & actual.keys()) if expected[name] != actual[name]]
    if problems:
        raise CorpusMismatchError(f"Corpus drift in {document_id}: {', '.join(problems)}")


def compute_corpus_version(manifest: CorpusManifest) -> str:
    """Short stable digest of the whole manifest."""
    canonical = json.dumps(manifest.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:VERSION_LENGTH]
