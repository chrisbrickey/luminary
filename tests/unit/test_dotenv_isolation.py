"""Unit suite isolation from a developer's `.env` file."""

import os
import runpy
from pathlib import Path
from typing import Callable

import pytest
from dotenv import load_dotenv

PROVIDER_VAR = "LLM_PROVIDER"
DOTENV_PROVIDER = "dotenv-provider"
SAMPLE_ENTRY_POINT = "scripts/chat.py"

StageEntryPoint = Callable[[str, dict[str, str]], Path]


@pytest.fixture
def staged_project(stage_entry_point: StageEntryPoint, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temp project whose `.env` sets a provider variable, used as the working directory."""
    # Register the variable with monkeypatch so a leaked value is removed after the test.
    monkeypatch.setenv(PROVIDER_VAR, "placeholder")
    monkeypatch.delenv(PROVIDER_VAR)
    project_root = stage_entry_point(SAMPLE_ENTRY_POINT, {PROVIDER_VAR: DOTENV_PROVIDER})
    monkeypatch.chdir(project_root)
    return project_root


def test_test_suite_disables_dotenv_loading() -> None:
    assert os.environ.get("PYTHON_DOTENV_DISABLED") == "1"


def test_load_dotenv_ignores_dotenv_file_in_tests(staged_project: Path) -> None:
    load_dotenv(staged_project / ".env")

    assert PROVIDER_VAR not in os.environ


def test_importing_entry_point_ignores_dotenv_file_in_tests(staged_project: Path) -> None:
    runpy.run_path(str(staged_project / SAMPLE_ENTRY_POINT), run_name="entry_point_probe")

    assert PROVIDER_VAR not in os.environ
