"""Entry points loading a local `.env` file."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

ENTRY_POINTS = (
    "chat_ui.py",
    "scripts/chat.py",
    "scripts/ingest.py",
    "scripts/scrape_wikisource.py",
    "scripts/embed_and_store.py",
    "scripts/run_eval.py",
    "src/eval/golden/scripts/query_for_golden_dataset.py",
    "src/eval/golden/scripts/generate_golden_dataset.py",
    "src/eval/golden/scripts/rechunk_expected_ids.py",
)

DB_PATH_VAR = "CHROMA_DB_PATH"
DOTENV_DB_PATH = "dotenv-chroma-db"
SHELL_DB_PATH = "shell-chroma-db"

# Imports the entry point without running main(), then reports the configured DB path.
PROBE = """
import runpy, sys
runpy.run_path(sys.argv[1], run_name="entry_point_probe")
from src.configs.common import VECTOR_DB_PATH
print(VECTOR_DB_PATH)
"""

StageEntryPoint = Callable[[str, dict[str, str]], Path]


@pytest.fixture
def run_probe(tmp_path: Path) -> Callable[[Path, str, dict[str, str]], str]:
    """Import a staged entry point in a fresh interpreter run from its project root."""
    probe_file = tmp_path / "probe" / "probe.py"
    probe_file.parent.mkdir()
    probe_file.write_text(PROBE)

    def _run(project_root: Path, entry_point: str, shell_env: dict[str, str]) -> str:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHON_DOTENV_DISABLED", DB_PATH_VAR)}
        env["PYTHONPATH"] = str(REPO_ROOT)
        env.update(shell_env)
        result = subprocess.run(
            [sys.executable, str(probe_file), str(project_root / entry_point)],
            cwd=project_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip().splitlines()[-1]

    return _run


@pytest.mark.integration
@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_entry_point_uses_value_set_only_in_dotenv(
    entry_point: str, stage_entry_point: StageEntryPoint, run_probe: Callable[[Path, str, dict[str, str]], str]
) -> None:
    project_root = stage_entry_point(entry_point, {DB_PATH_VAR: DOTENV_DB_PATH})

    assert run_probe(project_root, entry_point, {}) == DOTENV_DB_PATH


@pytest.mark.integration
@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
def test_shell_value_overrides_dotenv_value(
    entry_point: str, stage_entry_point: StageEntryPoint, run_probe: Callable[[Path, str, dict[str, str]], str]
) -> None:
    project_root = stage_entry_point(entry_point, {DB_PATH_VAR: DOTENV_DB_PATH})

    assert run_probe(project_root, entry_point, {DB_PATH_VAR: SHELL_DB_PATH}) == SHELL_DB_PATH
